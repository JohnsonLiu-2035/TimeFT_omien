<div align="center">
<!--
<img src="figs/logo.png" alt="Logo" width="120"/>
-->
<h1><b>
(NeuIPS'26) Rethinking Time Series Tokenization from a Frequency Domain Perspective
</b></h1>


<p align="middle">
  <a href="https://arxiv.org/abs/2610.28997"
     style="text-decoration: none; display: inline-block; margin: 2px;">
    <img
      src="https://img.shields.io/badge/TimeFT-Paper-red?logo=arxiv&logoColor=red"
      style="display: inline-block; vertical-align: middle;"
      alt="TimeFT Paper on arXiv"
    />
  </a>
 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://github.com/ME1682/TimeFT" target="_blank"
     style="text-decoration: none; display: inline-block; margin: 2px;">
    <img
      src="https://img.shields.io/badge/TimeFT-%20Code-536af5?logo=github&logoColor=white"
      style="display: inline-block; vertical-align: middle;"
      alt="TimeFT Code on GitHub"
    />
  </a>
 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/149503" target="_blank"
     style="text-decoration: none; display: inline-block; margin: 2px;">
    <img
      src="https://img.shields.io/badge/TimeFT-%20NeuIPS-536af5?logo=bookstack&logoColor=white&logoColor=purple"
      style="display: inline-block; vertical-align: middle;"
      alt="TimeFT Paper on NeuIPS"
    />
  </a>
</p>

</div>

**This repository provides source code and usage scripts for TimeFT.**

>
> 🙋 Please let us know if you find out a mistake or have any suggestions!
>
> 🌟 If you find this resource helpful, please consider to star this repository and cite our research:

## Updates/News:

🚩 **News** (Sep. 2026): TimeFT has been accepted to NeuIPS 2026! 🎉

## 🔍 What is TimeFT?

Tokenization that partitions time series into subsequences has become a foundational paradigm in modern time series modeling. However, we find that current tokenization strategies inherently introduce spectral distortions, forcing the learned representations to diverge from the true underlying patterns such as trend, periodicity, and seasonality, thereby impairing model performance. Through theoretical analysis from a frequency perspective, we derive the boundary conditions under which such distortions occur. To overcome this distortion, we propose **TimeFT**, a nearly distortion-free frequency-based tokenizer for time series data. TimeFT obtains tokens through frequency-domain partitioning, frequency shifting, and Nyquist sampling. The method does not have additional learnable parameters, incurs negligible computational complexity, and can serve as a drop-in replacement for existing tokenizers. Our extensive experiments on diverse tasks such as forecasting, classification, and anomaly detection demonstrate that TimeFT consistently and significantly improves performance.

<div align="center">
<img src="figs/main_TimeFT.png" alt="Logo" width="800"/>
</div>

## 🛠️ Setup

Use Python 3.11 for this reproduction. The pinned dependencies require Python
3.11 or newer (for example, SciPy 1.16.3), so the original Python 3.9 setup
instruction is incompatible with the current requirements. The author's exact
runtime version is not established by this dependency file.

Create a dedicated environment on the training server:

```bash
conda create -n timeft python=3.11 -y
conda activate timeft
```

Install a PyTorch build appropriate for the server's NVIDIA driver using the
[official PyTorch installation instructions](https://pytorch.org/get-started/locally/),
then install the remaining dependencies below. Let the selected PyTorch build
manage its CUDA runtime dependencies (`nvidia-*`). JAX has been removed from
the requirements because the current source code does not import it.

Python 3.11 is the reproduction target; full training compatibility will be
verified on the GPU server. After a successful run, record the installed package
versions with `python -m pip freeze > requirements-lock.txt`.

```
python -m pip install -r requirements.txt
```

## 📊 Evaluation

The [Table 5 reproduction report](reproduction/table5/report/REPORT.md) covers six paired PatchTST and TimeFT runs on ETTh1, ETTm1, and Weather. See the [experiment plan](reproduction/table5/PLAN.md) for configuration and procedure.

The [follow-up mechanism study](reproduction/mechanism/report/REPORT.md) tests how TimeFT's frequency-band boundary affects forecast means and evaluates the hypotheses on two held-out Weather years.

Append one entry per experiment batch to the [experiment log](reproduction/EXPERIMENT_LOG.md) with its purpose, setup, outcome, and evidence.

## 🔬 Independent Reproduction & Mechanism Study

This repository also contains an independent reproduction and follow-up study conducted by the repository maintainer. The work extends beyond running the original TimeFT code and includes source-code auditing, controlled experiments, tokenizer-level diagnostics, and end-to-end validation.

- **Table 5 paired reproduction:** six runs on ETTh1, ETTm1, and Weather (320 → 96, seed 2021), with PatchTST and PatchTST + TimeFT evaluated under a shared configuration.
- **Implementation audit:** identified and fixed a lazily initialized prediction head that was absent from the Adam optimizer parameter list; removed repeated debug-file writes and verified that the tokenizer output remained numerically identical.
- **Weather diagnosis:** conducted two-year holdout evaluation, missing-value cleaning and retraining, learning-rate schedule ablation, frequency-band error decomposition, and drift-based subgroup analysis.
- **Tokenizer geometry:** compared equal-width 20-token models, ran zero-training Ridge probes across 7 datasets × 3 prediction horizons, and identified 19 missing imaginary directions in the original 320-step TimeFT mapping.
- **End-to-end follow-up:** evaluated TimeFT-FullRank and Freq-CompactFullRank on Weather, then tested FullRank across ETTh1, ETTh2, and ETTm2.

**Main findings:** the Table 5 result is dataset-dependent; Weather's additional error is dominated by the forecast mean (DC); restoring the 19 missing directions recovers about 43% of the Weather DC gap in one controlled end-to-end comparison, while cross-ETT gains remain small and dataset-specific. A compact full-rank frequency representation still trails the equal-width time-domain PatchTST on Weather, highlighting the trade-off between frequency-global structure and temporal locality.

See the [complete reproduction and mechanism report](reproduction/SUMMARY.md), including figures, quantitative comparisons, evidence links, and limitations. Detailed experiment records remain available in the [experiment log](reproduction/EXPERIMENT_LOG.md).

Experiments can be run as follows:

```
$bash ./scripts/TimeFT.sh
```

## 🚀 Acknowledge
Special thanks to the following repositories for their invaluable code:

[Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [TimeMosaic](https://github.com/BenchCouncil/TimeMosaic).

## ✍️ Citation

```bibtex
@inproceedings{
Zelong2026TimeFT,
title={Rethinking Time Series Tokenization from a Frequency Perspective},
author={Zelong Tian and Ming Jin and Bo Du and Shirui Pan},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=pexLx2W7yd}
}
```
