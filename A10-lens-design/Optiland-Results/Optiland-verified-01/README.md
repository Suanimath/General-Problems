# Optiland 三题提交包

解压后，从 `submit` 子目录逐题上传对应的 `.optiland.json` 文件。每题只传一个镜头文件。

评分来自本机锁定环境的 v2.1.0 官方评测器。三题分数均越低越好。下表比较 2026-12-27 10:04 UTC 的[公开榜单](https://www.optiland.org/competitions)快照。榜首值按网页数据保留十位小数，差值是近似量。未代为提交，在线结果以赛方实测为准。

| 比赛 | 提交文件 | 本地分数 | 榜首快照 | 分数降低 |
|---|---|---:|---:|---:|
| [多色 RMS](https://www.optiland.org/competitions/minimize-rms-spot-size) | [rms.optiland.json](submit/rms.optiland.json) | 4.550172226594e-05 | 0.0000455169 | 0.03335% |
| [广角 MTF](https://www.optiland.org/competitions/wide-angle-lens-optimization) | [wide_angle.optiland.json](submit/wide_angle.optiland.json) | 0.004800780188958 | 0.0056071664 | 14.38135% |
| [消色差双片](https://www.optiland.org/competitions/minimize-chromatic-aberration) | [doublet.optiland.json](submit/doublet.optiland.json) | 0.004300572953815 | 0.0043006487 | 0.00176% |

## 多色 RMS

本地候选为 `fixed20`，6 片，焦距 49.50002 mm，f/4.079998，后焦距 10.00002 mm。验证和 FFT 检查中记录的 57,645 条光线均有效。

综合 RMS 为 0.1686374111 µm。

| 半视场 | 多色 RMS 半径（µm） |
|---:|---:|
| 0° | 0.152003846 |
| 7° | 0.119341309 |
| 10° | 0.142032622 |
| 12° | 0.162255243 |
| 14° | 0.241547791 |

最小正空气段轴向长度为 0.2 µm，含独立光阑分隔的空气段。

此设计贴近几何约束，装配公差很窄。微小的几何分数提升不能证明衍射成像显著改善。

## 广角 MTF

本地候选为 `e1_0`，8 片，焦距 23.55 mm，f/3.805，后焦距 16.2667 mm。验证和 FFT 检查中记录的 3,191,757 条光线均有效。

| 半视场 | 子午 MTF @ 20 lp/mm | 弧矢 MTF @ 20 lp/mm |
|---:|---:|---:|
| 0° | 0.94006653 | 0.94006653 |
| 10° | 0.93671292 | 0.94083889 |
| 20° | 0.93064339 | 0.93381486 |
| 30° | 0.90633918 | 0.92414654 |

256 到 512 光瞳采样的最大 MTF 变化为 0.0001481749。原评分使用 256 光瞳采样。

最小正空气段轴向长度为 4.989949 µm，含独立光阑分隔的空气段。

## 消色差双片

本地候选为 `plane`，2 片，焦距 101 mm，f/8.08，后焦距 73.903144 mm。验证和 FFT 检查中记录的 49,959 条光线均有效。

综合 RMS 为 1.3115750766 µm。

| 半视场 | 多色 RMS 半径（µm） |
|---:|---:|
| 0° | 0.985271975 |
| 1.5° | 1.029198458 |
| 3° | 1.769371983 |

最小正空气段轴向长度为 968.2303 µm，含独立光阑分隔的空气段。

入瞳直径 12.5 mm，轴向 F-C 焦差 0.0139703001 mm，全长 250.258674 mm。

独立平面光阑在第一凸面的顶点处，与其相切。该空气段轴向厚度为 0。此题领先幅度很小。

## 复核方法

运行 `python verify.py` 检查文件摘要、处方、约束、光线以及总分计算。此项只需要 Python 3.10 或更新版本。

在[赛事评测器 v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 的锁定环境执行下列命令，可从提交文件重新追迹。可加 `--only rms`、`--only wide_angle` 或 `--only doublet` 单独复测。

```bash
python verify.py --judge /path/to/challenges-eval
```

[赛题规则](https://github.com/optiland/challenges-eval/blob/v2.1.0/RULES.md)规定曲面、玻璃、轴向位置及全光瞳通过条件。这里的结果仅对应标称设计，不构成制造、装调或实物像质保证。
