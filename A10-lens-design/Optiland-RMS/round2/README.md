# Optiland RMS 挑战赛 · 第二轮

**[比赛入口](https://www.optiland.org/competitions)　[推荐提交的镜头文件](models/bassarab.optiland.json)　[发布版复评结果](runs/rel_bassarab.json)**

进入 **Minimize RMS Spot Size**，在 **Submit Your Design** 区域登录并选择 `bassarab.optiland.json`。这个文件是六片球面镜头的 Optiland 导出件。其余 JSON、报告及 ZIP 供复算存档。助手没有登录或代投。

2026-12-27 09:22 UTC 查看[公开榜单](https://www.optiland.org/competitions)，Yin 的显示值为 4.9069×10⁻⁵。下列数据来自本地锁定引擎。队伍的实际排名以网站新判分为准。公开设计和耗时未知，不能据此断言在同算力下超越对方算法。

| 方案 | 本地 M ↓ | 综合 RMS，µm ↓ | M 相对榜首下降 | 最小轴向空气隙 | 100 lp/mm 平均 MTF ↑ |
|---|---:|---:|---:|---:|---:|
| [Bassarab](models/bassarab.optiland.json) | 4.551692221×10⁻⁵ | 0.168666 | 7.239% | 0.2 µm | 0.67929 |
| [LAH52，胶合](models/lah52.optiland.json) | 4.773444027×10⁻⁵ | 0.172725 | 2.720% | 50 µm | 0.67934 |
| [Bright，较大光圈](models/bright.optiland.json) | 4.893282677×10⁻⁵ | 0.174880 | 0.278% | 0.2 µm | 0.68344 |
| 公开第一名，按显示值换算 | 4.9069×10⁻⁵ | 0.175123 | — | 未知 | 未知 |
| [第一轮自研](../best.report.json) | 1.520865064×10⁻⁴ | 0.308308 | — | — | 0.68693 |

[计分规则](https://www.optiland.org/competitions/rules)采用五视场多色几何斑半径。M 为五个 (Rᵢ / 25 µm)² 的平均值，综合 RMS 为 25√M µm。Bassarab 的 RMS 相对公开值低 3.687%。MTF 是额外的衍射模拟，取五个视场和两个方向的算术平均，不计入比赛。第一轮镜头在这个频率的对比度仍更好，不能把几何评分的改善直接换算成真实照片的清晰度。

## 推荐处方的验收

- [API 报告](models/bassarab.report.json)和用赛事 [v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 独立读取导出文件的 [CLI 报告](runs/rel_bassarab.json) 解析后逐项相同。eligible 与 official 均为真，八项约束通过，零违规。official 表示引擎锁定检查通过，线上状态须另行确认。
- 15 个验证视场、三波长的 57,645 条常规测试光线全部通过。官方积分从 16 环 × 64 方位加密至 32 环 × 128 方位，最大 RMS 变化 1.29×10⁻¹⁵ mm。另写的物理追迹器使用错开方位的 18 环 × 72 方位网格，五视场最大差异 4.49×10⁻¹² µm，见[日志](runs/phys_bassarab.log)。
- EFL 49.50015 mm，f/4.07998，后焦距 10.00015 mm，系统总长 79.9997 mm，最小玻璃中心厚度 2.00015 mm，最小边厚 1.00113 mm，最大绝对畸变约 0.294%。推荐文件 SHA-256 为 `dc58810f5c5faac2e073fa2309421868532e57cdcb2088fba495d58bc53c3776`。
- [独立扰动试验](runs/sensitivity_bassarab.csv)显示，第 4、5 片之间的间隔增加 1 µm、同时保持传感器的绝对位置时，RMS 增加约 1.566 µm。这个试验只分析灵敏度，未对扰动后的设计重新申请比赛判分。需要装配余量时应优先研究胶合版。两者均未做实物验证。

| 视场 | 0° | 7° | 10° | 12° | 14° |
|---|---:|---:|---:|---:|---:|
| Bassarab RMS，µm | 0.152057 | 0.119378 | 0.142065 | 0.162264 | 0.241569 |
| LAH52 RMS，µm | 0.156632 | 0.113487 | 0.143409 | 0.165723 | 0.252442 |

## 研究资料

[原理与对照](METHODS.md) · [复现说明](REPRODUCE.md) · [27 次本地判分](scores.csv) · [三种最终方案核验](verified.json) · [硬件采样](resources.json) · [预先记录的配对计划](PAIRED_PLAN.md) · [配对实验结果](runs/paired_summary.csv)

本轮 26 个导出设计合格，其中 14 个分数低于上述快照，包含相近变体，不能当作 14 次独立成功。一个旧设计在玻璃目录光谱校验中失败，原始报告保留。models 下的普通 JSON 与 NPZ 是优化参数或检查点，只有后缀为 .optiland.json 的文件是镜头导出件。
