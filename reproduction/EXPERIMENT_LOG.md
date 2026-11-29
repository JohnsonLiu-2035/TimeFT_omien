# TimeFT 实验日志

按时间在末尾追加。每轮记录日期、状态、目的、设置、主要结果、结论和证据链接。失败或中止也留一条，写明停在哪一步。

## 2026-11-25 · Table 5 核心复现 · 已完成

- **目的**　检验加入 TimeFT 后，PatchTST 在三个数据集上的预测误差是否按论文所示下降。
- **设置**　ETTh1、ETTm1、Weather 各做一组配对训练。输入 320 步，预测 96 步，固定种子 2021，共六次。试运行核对了 `head.linear` 能随优化器更新。
- **结果**　加入 TimeFT 后，ETTh1 的总 MSE 从 **0.3821** 降到 **0.3780**，ETTm1 从 **0.2900** 升到 **0.2907**，Weather 从 **0.1513** 升到 **0.1587**。
- **结论**　Weather 的误差增量约 **98%** 来自未来 96 步的平均值误差，后续据此检查整体预测水平偏差。
- **证据**　[实验计划](table5/PLAN.md) · [复现报告](table5/report/REPORT.md) · [六次训练指标](table5/report/analysis/table5.csv)

## 2026-11-26 · Weather 均值误差机制检查 · 已完成

- **目的**　检验 TimeFT 的频带边界盲区能否解释 Weather 的均值劣势，并确认差距能否跨年复现。
- **设置**　复用原六个模型权重，用 2020 年诊断，以同一测站的 2021 年数据检验。翻转或去掉频带边界的振荡分量，以相邻频率作对照。
- **结果**　2021 年 8,316 个窗口上，TimeFT 的均值 MSE 比 PatchTST 高 **0.00852**。受控周期实验确认分词盲区，96 步的最坏配对均值 MSE 至少为 **0.03255**，80 步的对应下界为 **0**。
- **结论**　相同的分词信息损失，对不同预测长度的均值影响可能不同。真实天气中去掉边界分量和去掉邻频分量的影响接近，Weather 差距的主要成因仍待确定。另发现训练段有 80 行缺测占位值，重评分后均值差距仍在。
- **证据**　[实验方案](mechanism/PLAN.md) · [首轮日志](mechanism/report/evidence/remote/run-log.txt) · [均值误差表](mechanism/report/analysis/baseline.csv) · [完整机制报告](mechanism/report/REPORT.md)

## 2026-11-26 · Weather 2022 留出验证 · 已完成

- **目的**　复核均值劣势，检验近期信息能否改善预测，以及只在近期变化大时才修正是否有效。
- **设置**　冻结 Weather 两个模型，用 2020 年数据拟合修正规则。在同一测站的 2022 年数据上比较只做线性校准、始终使用近期统计量、仅在近期变化大时使用近期统计量。
- **结果**　7,543 个窗口上，TimeFT 的原均值 MSE 比 PatchTST 高 **0.00837**。始终使用近期统计量，相对仅线性校准使 TimeFT 的均值 MSE 降低 **0.00287**。只在近期变化大时修正，全年收益接近零。
- **结论**　均值劣势在同一测站两个留出年份都复现。近期变化大的窗口原本误差更大，近期统计量的修正收益主要出现在其余窗口。证据范围为同一测站和一个训练种子。
- **证据**　[留出协议](mechanism/FOLLOWUP.md) · [追加验证日志](mechanism/report/evidence/remote_followup/run-log.txt) · [修正对照表](mechanism/report/analysis/locked_gate.csv)

## 2026-11-27 · 低集中度收益与漂移归因 · 已完成

- 复用原测试窗口，按预测频段、步长和通道拆分误差，并用隔离时间段检验固定平滑滤波。ETT 两组在低集中度窗口的收益主要在低频及后 48 步。滤波在 ETTh1 上复现约四分之一的形状收益，在 ETTm1 上未改善。Weather 没有低集中度形状优势。
- 清洗 Weather 训练集 80 行占位值后从头配对重训，同尺度测试的 TimeFT 均值 MSE 仍比 PatchTST 高 0.00533。按同一通道内的漂移比较，ETTh1 最强漂移组的均值误差反而改善 21.8%。本轮保留原学习率调度。
- [误差归因报告、复核与命令](attribution/report/REPORT.md) · [清洗重训对照](attribution/report/Weather/control.csv) · [逐步误差图](attribution/report/attribution.png)

## 2026-11-27 · 学习率调度单因素对照 · 已完成

- **目的**　检验清洗后 Weather 的水平误差和预测平滑度，以及 ETTh1 的低集中度窗口收益，是否随学习率调度而改变。
- **设置**　仅新增四次训练，两组数据各配对训练 PatchTST 和 TimeFT。使用仓库原有 cosine 调度，与已完成的同数据 type1 基线对照。固定种子 2021、起始学习率 5e-5、70 轮上限、验证集早停 patience=5。
- **判读**　在相同测试起点上计算两种调度的模型差，以及调度切换导致的差值变化。DC 和平滑度若出现不同方向，分别解释。时间块区间沿用 416 个起点。
- **四次训练**　cosine 的验证最优轮 / 停止轮分别为 Weather PatchTST 3/8、Weather TimeFT 4/9、ETTh1 PatchTST 4/9、ETTh1 TimeFT 13/18。Weather 跨调度均为 RTX 3090；ETTh1 旧权重来自 RTX 4090 D。
- **结果**　清洗 Weather 的 DC MSE 差从 +0.00533 到 +0.00349，剩余差距的 95% 区间为 [+0.00108, +0.00615]，差距变化的区间为 [−0.00376, +0.00017]。相邻步差分均方从 TimeFT 低 66.3% 到低 0.7%，时间方差反向。ETTh1 的 Q1 总 MSE 差为 −0.02902，但两模型绝对测试误差均上升。
- **结论**　相对平滑程度对调度高度敏感。Weather 的平均水平劣势在 cosine 下依然存在，单独改变学习率不足以消除它，剩余误差的具体架构来源仍未分离。
- **证据**　[完整实验报告](lr_schedule/report/REPORT.md) · [对应模型与调度的配对区间](lr_schedule/report/contrasts.csv) · [逐轮日志](lr_schedule/report/epochs.csv) · [四次训练原始输出](lr_schedule/report/evidence/)

## 2026-11-29 · Weather 分词黑盒对照 · 已完成

- **设置**　复用清洗后 Weather 的两份 cosine 预测。仅新增 PatchTST-20tok 一次训练，`patch_len=16`、`stride=16`、右补 0，预测头宽 10,240。数据哈希、编码器初始哈希、种子 2021 和 RTX 3090 均与对照匹配。
- **等宽对照**　PatchTST-20tok 总 MSE 0.19795、DC MSE 0.08809、形状 MSE 0.10986，最佳第 4 轮，第 9 轮早停。DC MSE 相对 cosine PatchTST 降低 0.00182，95% 时间块区间为 [−0.00326, −0.00028]，相对 cosine TimeFT 降低 0.00531，区间为 [−0.00834, −0.00241]。
- **岭回归**　投影前时域 320 维与频域 7,140 维的测试 DC MSE 分别为 0.10874 和 0.11048。配对差 TimeFT 减 PatchTST-20tok 为 +0.00174 [+0.00076, +0.00297]。特征标准化和 `alpha` 由验证集选择，两个最优值均在 `10⁻⁸` 到 `10⁸` 的网格内部。两步比较共用 10,444 个测试起点和 416 起点的时间块。
- **结论**　匹配 token 数和预测头宽度后，时域模型仍有 DC 优势。投影前也已出现线性 DC 读出差距，支持将排查定位到频域分词模块。
- **证据**　[完整配对指标与选参](lr_schedule/report/tokenizer_test.json) · [探针与评估代码](lr_schedule/tokenizer_test.py)

## 2026-11-29 · 长期预测数据集的原始分词 DC 探针 · 已完成

- **设置**　ETTh1、ETTh2、ETTm1、ETTm2、清洗 Weather、Electricity 和 Traffic。固定输入 320 步，预测 80、96、192 步。用相同的零神经训练 Ridge 协议比较 PatchTST-20tok（320 维）和 TimeFT 原始分词（7,140 维）。验证集独立选择特征标准化及 33 档 `alpha`。区间在配对测试起点上循环抽取 2,000 次，块长为输入加预测长度。
- **结果**　TimeFT 测试 DC MSE 在 21/21 个组合中较高，17 个区间全在零以上。区间跨零的四组是 ETTm1 的 192 步以及 ETTm2 的三个长度。Weather 的相对差为 0.80%–1.76%，是三个长度上差距最大的数据集。验证集赢、测试集输的三个组合全部来自 Weather。42 次选参中有 11 次选到网格下界。
- **复核**　Weather 96 步的原样本数、DC 差及区间复现先前探针。各长度保留原切分下所有合法起点，Weather 保留清洗文件的原始行序，包括训练段的一处重复时间戳。
- **证据**　[21 组配对总表](lr_schedule/report/tokenizer_scan.csv) · [扫描脚本](lr_schedule/tokenizer_scan.py)

## 2026-11-29 · 频域分词列空间与 DC 误差 · 已完成

- **设置**　复用同一批 7 个数据集和 3 个预测长度的 Ridge 切分与配对区间。比较原始、正交、补虚部、补虚部再正交和附加最后 16 步均值的 TimeFT 表示，以 PatchTST-20tok 为对照。同时保留关闭标准化的各向同性岭惩罚对照。
- **几何**　原映射秩 301，补入以 `1/320` 缩放的 19 个起点虚部后秩为 320。原非零奇异方向的条件数为 1.95。原列空间重构最后一步和最后 16 步均值的平方误差分别为 0.0625 和 0.00390625，均占目标向量平方范数的 6.25%。
- **结果**　关闭标准化后，秩 301 的正交表示在 21 组均落后，20 组区间全在零以上。补虚部后的满秩正交表示在 21 组均与 PatchTST-20tok 重合。沿用验证集自动选参时，直接补虚部相对原 TimeFT 改善 20 组，19 组区间全在零以下。Weather 正交化缩小三个长度的测试差距约 76%、60% 和 23%，原映射关闭标准化则缩小约 78%、80% 和 87%。自动选参下，附加近期均值在 7 组消除过半劣势，在 Weather 仅消除约 1.5%–1.8%。
- **结论**　缺失的 19 个方向带来可复现的线性 DC 读出劣势。Weather 的额外放大还与验证集选出的标准化及岭惩罚组合有关。
- **证据**　[算子几何](lr_schedule/report/tokenizer_geometry.json) · [逐组误差](lr_schedule/report/tokenizer_geometry_metrics.csv) · [配对区间](lr_schedule/report/tokenizer_geometry_contrasts.csv) · [实验脚本](lr_schedule/tokenizer_geometry.py)

## 2026-11-29 · 满秩频域分词的端到端对照 · 已完成

- **设置**　清洗 Weather，320→96，种子 2021，cosine，RTX 3090。复用原 TimeFT 与 PatchTST-20tok，只训练 TimeFT-FullRank 和 Freq-CompactFullRank。两组均为 20 个 token，预测头宽 10,240，编码器初始哈希一致。
- **开训前核验**　FullRank 每 token 附加 19 个按 0.01767767 缩放的虚部，映射秩 320、条件数 1.95。Compact 以正交实频谱重排为 20×16，映射秩 320、条件数 1.00，参数量与 PatchTST-20tok 同为 7,297,120。
- **结果**　FullRank 总、DC、形状 MSE 为 0.20135、0.09112、0.11023，最佳/停止轮为 7/12。相对原 TimeFT，DC 差为 −0.00229 [−0.00434, −0.00017]，补回约 43% 的原 DC 差距。Compact 对应 MSE 为 0.20299、0.09208、0.11092，最佳/停止轮为 2/7。Compact 减 FullRank 的 DC 差为 +0.00096 [−0.00089, +0.00283]，两种频域变体相比 PatchTST-20tok 均仍有 DC 劣势。
- **结论**　补回虚部并对齐尺度在本次端到端对照中改善了 DC。紧凑全频谱分词同时改变 token 组织，结果未达到优于 FullRank 且追平 PatchTST-20tok 的判据。
- **证据**　[四模型指标、配对区间及损失](lr_schedule/report/fullrank_e2e.json) · [几何核验与评分代码](lr_schedule/fullrank_e2e.py)

## 2026-11-29 · 满秩 TimeFT 的跨 ETT 端到端检验 · 已完成

- **设置**　复用 ETTh1 的 3090 cosine TimeFT，只追加 FullRank。ETTh2、ETTm2 各配对训练 TimeFT 与 FullRank。共 5 次训练，320→96，种子 2021，RTX 3090，早停 patience=5。每对编码器初始哈希一致，FullRank 虚部尺度为 0.01767767。
- **结果**　ETTh2 的总体和 DC MSE 配对差分别为 −0.000682 [−0.000907, −0.000492] 和 −0.000592 [−0.000807, −0.000408]。ETTh1 的两项点估计差分别为 +0.000053 和 +0.000109，ETTm2 为 −0.000014 和 −0.000012，两套数据的两项区间均跨零。
- **结论**　ETTh2 复现了较小但稳定的改善，ETTh1 与 ETTm2 的点估计接近零。阶段 1 在 Weather 上的改善幅度在本轮三套 ETT 设置中没有复现。
- **证据**　[六模型指标和配对区间](lr_schedule/report/fullrank_cross_dataset.json) · [五次训练入口](lr_schedule/fullrank_cross_dataset.sh) · [配对核验代码](lr_schedule/fullrank_cross_dataset.py)
