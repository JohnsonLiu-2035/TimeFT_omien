# TimeFT 复现与机制诊断：完整实验总结

> 目标论文：**Rethinking Time Series Tokenization from a Frequency Perspective**（TimeFT，NeurIPS 2026）  
> 仓库：[`JohnsonLiu-2035/TimeFT_omien`](https://github.com/JohnsonLiu-2035/TimeFT_omien)  
> 实验主线：Table 5 配对复现 → Weather 误差诊断 → 分词算子几何分析 → FullRank 端到端检验

## 摘要

本项目从复现 TimeFT 论文 Table 5 出发，进一步分析了 Weather 上出现的系统性预测水平（DC）劣化，并将诊断推进到输入分词算子本身。实验包括公开代码审计、三数据集配对训练、跨年份留出验证、Weather 数据清洗、学习率调度对照、等宽 PatchTST 对照、七数据集线性探针、分词映射秩分析，以及 FullRank 变体的端到端验证。

**核心结论：**

1. **TimeFT 的收益依赖数据集和基线起点。** 在固定配置下，ETTh1 的 MSE 有小幅改善，ETTm1 基本持平，Weather 明显变差。ETTh1、ETTm1 的 TimeFT 绝对 MSE 接近论文结果，但本次 PatchTST 基线更强，因此相对收益显著收窄。
2. **Weather 的主要问题是预测水平，而不是高频形状。** 原始 Table 5 对照中，约 98% 的额外 MSE 来自未来 96 步平均水平误差。跨年份留出、训练数据清洗和 cosine 学习率对照后，DC 劣势仍然存在。
3. **TimeFT 原始映射有可验证的降秩盲区。** 320 维输入映射到 7,140 维特征，但数值秩只有 301；19 个缺失方向对应特定频带起点的虚部。补回这些方向后，零训练线性探针的 21 组差距归零。
4. **补回信息可以修复一部分误差，但不足以建立普适优势。** FullRank 在清洗 Weather 上修复约 43% 的 DC 差距；跨 ETT 端到端实验中，只有 ETTh2 出现小幅且稳定的改善。紧凑满秩频谱表示在 Weather 上仍落后于等宽时域 PatchTST，提示时间局部性也是重要因素。

## 1. Table 5 配对复现

### 实验设置

- 数据集：ETTh1、ETTm1、Weather。
- 输入长度 320，预测长度 96，预测全部通道。
- 固定随机种子 2021；每个数据集分别训练 PatchTST 与 PatchTST + TimeFT，共六次正式训练。
- 优化器 Adam，Batch Size 32，初始学习率 (5\times10^{-5})，使用公开实现的 `type1` 调度，最多 70 个 epoch，Early Stopping patience=5。
- ETT 使用公开加载器的固定时间切分；Weather 使用 70/10/20 切分。标准化只拟合训练段。
- 两组共享相同的编码器初始化哈希、数据切分和位置编码策略。作者逐数据集超参数搜索的完整配置未公开，因此本实验采用固定配对配置，不将其表述为对作者搜索流程的逐项复刻。

### 结果

| 数据集 | 论文 PatchTST MSE | 论文 +TimeFT MSE | 本次 PatchTST MSE | 本次 +TimeFT MSE | 本次相对变化 |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.403 | 0.376 | 0.3821 | 0.3780 | −1.08% |
| ETTm1 | 0.321 | 0.290 | 0.2900 | 0.2907 | +0.27% |
| Weather | 0.155 | 0.147 | 0.1513 | 0.1587 | +4.87% |

相对变化按 `(TimeFT − PatchTST) / PatchTST` 计算，负值代表 TimeFT 误差更低。

![Table 5 配对复现 MSE 对照](summary_figures/table5_mse.svg)

ETTh1、ETTm1 的 TimeFT 绝对 MSE 分别为 0.3780、0.2907，与论文的 0.376、0.290 接近；但本次 PatchTST 基线分别比论文低 0.0209、0.0310。更强的复现基线解释了相对收益大幅收窄的一部分。Weather 的 PatchTST 基线也比论文低 0.0037，而 TimeFT 比论文高 0.0117，最终收益方向反转。

完整的 MSE、MAE、训练时间、参数量及配置见[Table 5 复现报告](table5/report/REPORT.md)和[原始指标表](table5/report/analysis/table5.csv)。

## 2. 公开代码审计与复现流程修正

复现前检查公开实现，发现两个会影响实验可靠性的实现问题：

- **预测头延迟初始化。** `Models/FreqTokenizer.py` 中的 `FlattenHead.linear` 在首次前向时才创建，而 Adam 优化器此前已经保存参数列表。使用真实 ETTh1 窗口实测，公开实现预测头梯度 L2 为 6.8680，但执行 `optimizer.step()` 后权重更新 L2 为 0。实验版将线性层移至模型初始化阶段注册；短跑中两组预测头权重更新 L2 分别为 0.04570、0.04957。
- **前向调试 I/O。** `layers/FreqEmbed.py` 前向中存在反复写入 `data.npy` 的调试操作。移除该 I/O 后，通过投影前 hook 验证，原始 token 最大绝对差为 0。

实验统一使用 TSLib 位置编码策略、固定种子 2021，并通过 SHA-256 锁定编码器初始权重与数据切分。原始上游代码保留，实验修改和新增分析代码放在 `reproduction/` 下。

## 3. Weather：预测水平误差的诊断

### 3.1 跨年份留出验证

冻结原模型权重，在同一测站的两个独立年份上检查 DC 误差：

| 测试年份 | 测试窗口数 | TimeFT − PatchTST 的 DC MSE 差 |
|---|---:|---:|
| 2021 | 8,316 | +0.00852 |
| 2022 | 7,543 | +0.00837 |

两个年份的 DC 差均约高 8%，约占对应总 MSE 差的 86%。这说明 Weather 的预测水平劣势在两个留出年份中均出现。

### 3.2 缺测占位值清洗

Weather 训练段发现 80 行中的 81 个缺测占位值。对训练段进行线性插值清洗后，从头配对训练两种模型，并在统一标准化尺度上评价：

- TimeFT 的 DC MSE 仍高于 PatchTST **0.00533**。
- 95% 时间块 Bootstrap 区间为 **[0.00275, 0.00816]**。
- 相对 PatchTST 的 DC MSE 高约 **5.9%**。

数据清洗改变了误差数值，但不足以解释或消除 DC 劣势。

### 3.3 学习率调度对照

在清洗后的 Weather 上，将快速衰减的 `type1` 调度替换为 cosine：

| 调度 | 总 MSE 差 | DC MSE 差 | 形状 MSE 差 |
|---|---:|---:|---:|
| type1 | +0.00435 | +0.00533 | −0.00098 |
| cosine | +0.00424 | +0.00349 | +0.00075 |

差值均为 TimeFT 减 PatchTST。cosine 将 DC 差从 +0.00533 缩小到 +0.00349，95% 区间仍为正值 **[+0.00108, +0.00615]**；与此同时，TimeFT 原有的形状误差优势转为轻微劣势，总 MSE 差几乎不变。

![Weather 的 DC、形状和总误差差值](summary_figures/weather_dc_decomposition.svg)

预测平滑度对学习率调度高度敏感：Weather 相邻步差分均方的模型差距，从 TimeFT 比 PatchTST 低 66.3% 缩小到仅低 0.7%；TimeFT 的预测时间方差则从较低变为高 11.4%。因此，早期观察到的过度平滑很大程度上受优化调度影响，而剩余 DC 劣势需要单独解释。

### 3.4 漂移与频谱集中度分组

同一通道内按历史漂移分组后，ETTh1 的七个通道全部呈现高漂移组 TimeFT 更优，最高漂移组相对改善 21.8%；Weather 的最大 DC 劣势反而出现在低漂移组（+19.9%），高漂移组约为 +8.9%。

低频谱集中度与 TimeFT 收益的关系也具有数据集差异：在 ETT 上可以观察到一定收益集中现象，但在 Weather 去均值后不成立。因此，“强漂移必然导致 TimeFT 的 DC 劣势”或“越接近单一周期越受益”都不足以作为普遍解释。

更多跨年、数据清洗、频段分解和漂移分析见[机制报告](mechanism/report/REPORT.md)与[误差归因报告](attribution/report/REPORT.md)。

## 4. 定位到分词算子：等宽对照、线性探针与几何分析

### 4.1 等宽 20-token 对照

为排除 token 数和预测头宽度差异，在清洗后的 Weather、cosine 调度下，将 PatchTST 改为 `patch_len=16`、`stride=16`、`padding=0`，形成 PatchTST-20tok。它与 TimeFT 均为 20 个 token，预测头宽度均为 10,240。

PatchTST-20tok 的总 MSE 为 **0.19795**，DC MSE 为 **0.08809**。相对 TimeFT 的 DC MSE 差为 **−0.00531**，95% 区间为 **[−0.00834, −0.00241]**。

### 4.2 投影前零训练 Ridge 探针

在 Transformer 投影之前，比较时域 PatchTST-20tok 的 320 维输入特征与 TimeFT 的 7,140 维原始特征：

| 表示 | 测试 DC MSE |
|---|---:|
| PatchTST-20tok | 0.10874 |
| TimeFT 原始特征 | 0.11048 |

TimeFT 减 PatchTST-20tok 的配对差为 **+0.00174 [ +0.00076, +0.00297 ]**。这说明在进入 Transformer 之前，线性 DC 读出差距已经存在。

### 4.3 七数据集 × 三预测长度扫描

覆盖 ETTh1、ETTh2、ETTm1、ETTm2、清洗 Weather、Electricity、Traffic；预测长度为 80、96、192，共 21 组组合。

- 原始 TimeFT 特征的测试 DC MSE 在 **21/21** 组中高于 PatchTST-20tok。
- 其中 **17/21** 组的 95% 时间块区间严格大于零。
- 补回 19 个缺失虚部并正交化后，21/21 组与 PatchTST-20tok 的差距在浮点精度范围内归零。

![21 组零训练 Ridge 扫描汇总](summary_figures/ridge_scan.svg)

### 4.4 算子秩与缺失方向

输入为 320 步时，TimeFT 原始特征矩阵形状为 **320 × 7,140**，数值秩只有 **301**。缺失的 19 个方向恰好对应频率 bin 8、16、…、152 的子带起点虚部。

对历史末端值 (x[319]) 与最后 16 步均值，从原映射列空间进行线性重构时，最小平方误差占目标向量平方范数的比例均为 **1/16 = 6.25%**。补回这 19 个虚部后，映射秩恢复为 320。原始高维特征中的冗余还会与标准化和验证集选出的 Ridge 惩罚参数发生交互；正交化或关闭标准化，可将 Weather 测试差距缩小约 60%–87%。

![TimeFT 原始映射的秩与缺失方向](summary_figures/tokenizer_geometry.svg)

## 5. FullRank 端到端检验

### 5.1 清洗 Weather 上的四模型比较

在清洗后的 Weather 上，固定输入 320、预测 96、种子 2021、cosine 调度和 RTX 3090，对比四种 20-token 模型：

| 模型 | 秩 / 条件数 | 参数量 | 总 MSE | DC MSE |
|---|---:|---:|---:|---:|
| PatchTST-20tok（时域） | 320 / 1.00 | 7,297,120 | 0.19795 | 0.08809 |
| TimeFT-FullRank | 320 / 1.95 | 7,481,952 | 0.20135 | 0.09112 |
| Freq-CompactFullRank | 320 / 1.00 | 7,297,120 | 0.20299 | 0.09208 |
| TimeFT（原版） | 301 / 1.95 | 7,472,224 | 0.20356 | 0.09340 |

![清洗 Weather 四模型 DC MSE 对照](summary_figures/weather_fullrank.svg)

TimeFT-FullRank 相对原 TimeFT 的 DC 差为 **−0.00229 [−0.00434, −0.00017]**，约修复原始 TimeFT 与 PatchTST-20tok 之间 43% 的 DC 差距。但 FullRank 的 DC MSE 仍高于 PatchTST-20tok 0.00303。Freq-CompactFullRank 的秩、条件数和参数量与 PatchTST-20tok 对齐，DC MSE 仍高 0.00399。这表明恢复满秩本身不足以消除 Weather 上的差距；纯频域表示的时间局部性损失仍是需要考虑的结构因素。

### 5.2 跨 ETT 数据集验证

在 ETTh1、ETTh2、ETTm2 上比较 TimeFT-FullRank 与 TimeFT。差值为 FullRank 减 TimeFT：

| 数据集 | TimeFT DC MSE | FullRank DC MSE | DC 差 | 95% 时间块区间 |
|---|---:|---:|---:|---:|
| ETTh1 | 0.06303 | 0.06314 | +0.000109 | [−0.003960, +0.004141] |
| ETTh2 | 0.14333 | 0.14274 | −0.000592 | [−0.000807, −0.000408] |
| ETTm2 | 0.08590 | 0.08589 | −0.000012 | [−0.000609, +0.000468] |

![FullRank 相对 TimeFT 的跨 ETT DC MSE 差及区间](summary_figures/cross_ett_fullrank.svg)

只有 ETTh2 出现小幅但稳定的改善；ETTh1 与 ETTm2 的差值接近零，区间均跨零。Weather 上约 43% 的 DC 差距修复幅度没有在这三组 ETT 端到端实验中复现。

## 6. 结论与研究启示

本项目形成了从代码审计、配对复现、外部混杂因素排查、分词算子几何分析到端到端效应量验证的完整证据链。

1. **评价新分词器时，必须对齐强基线。** 相对收益高度依赖 PatchTST 基线本身；仅报告相对百分比容易掩盖基线起点差异。
2. **总 MSE 需要拆解。** 对 Weather 这类水平误差主导的数据集，应同时报告 DC MSE 与去均值后的 Shape MSE，避免将水平偏差误读为形状或频率拟合问题。
3. **满秩是必要的结构性质之一，但不是充分条件。** 补回缺失虚部改善了线性读出与部分端到端结果，却没有在所有数据集上带来稳定收益。
4. **时域局部性与频域全局性存在结构权衡。** 即便满秩、条件数为 1 的紧凑纯频域表示，在 Weather 上仍落后于等宽时域 PatchTST。后续更值得探索的是兼顾时域近期局部信息与频域周期结构的混合或多视角表示，而非简单以单一域替代另一域。

## 7. 证据边界与局限

- 所有端到端神经网络训练基于随机种子 2021 和固定配置；没有进行逐数据集超参数网格搜索。
- 报告中的 95% 区间来自固定训练权重下的循环移动时间块 Bootstrap（块长 416 个测试起点，2,000 次重采样），描述测试时间段的不确定性，不覆盖多随机种子或跨站点方差。
- Weather 与跨 ETT FullRank 对照在 RTX 3090 上完成；ETTh1 的 type1 与 cosine 对比涉及 RTX 4090 D 与 RTX 3090。
- 尚未在 Electricity、Traffic 上进行 FullRank 端到端训练；也尚未在 PhaseFormer 主干、分类或异常检测任务上验证。

因此，当前结论应限定在已测试的数据集、预测长度、训练种子和模型配置内。

## 8. 复算入口与证据索引

| 内容 | 仓库位置 |
|---|---|
| Table 5 配对复现 | [table5/report/REPORT.md](table5/report/REPORT.md) |
| Weather 跨年与频带机制 | [mechanism/report/REPORT.md](mechanism/report/REPORT.md) |
| 数据清洗、分组和误差归因 | [attribution/report/REPORT.md](attribution/report/REPORT.md) |
| 学习率、Ridge 探针、算子几何与 FullRank | [lr_schedule/report/REPORT.md](lr_schedule/report/REPORT.md) |
| 按时间记录的实验日志 | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |
| 7 数据集 × 3 预测长度扫描 | [tokenizer_scan.csv](lr_schedule/report/tokenizer_scan.csv) |
| 分词几何与列空间对照 | [tokenizer_geometry.json](lr_schedule/report/tokenizer_geometry.json) |
| Weather FullRank 端到端结果 | [fullrank_e2e.json](lr_schedule/report/fullrank_e2e.json) |
| 跨 ETT FullRank 结果 | [fullrank_cross_dataset.json](lr_schedule/report/fullrank_cross_dataset.json) |

在项目根目录中，主要分析入口包括：

```bash
python -m reproduction.table5.analyze results/table5
python -m reproduction.attribution.analyze
python -m reproduction.lr_schedule.analyze
python -m reproduction.lr_schedule.plot
```

训练预测数组、checkpoint 和部分运行日志保存在本地实验结果目录；仓库中的报告、配置、指标、哈希清单和分析脚本用于追溯实验过程与复算公开结果。
