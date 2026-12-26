# 既完成全程又满足精度要求

[统计定义与预设](PLAN.md) · [计算程序](joint.py) · [首轮](../climate/README.md) · [后半程与留出复验](../sweep/README.md)

为避免将未完成轨道静默排除，每一项的分母都是全部起点。只有完成整段且主误差 $d_{\log E}$ 不大于指定值才计入。0.10、0.15、0.20 的单位是对数谱差，不能解释成总能量的百分数。下表三个阈值和全程列都先列候选再列对照。预算同时看同步秒、CUDA 事件秒和等效变换数。经验占优要求在**每一个有限的误差阈值**上通过数都不少于对照，至少一处更高。

| 窗口与配对 | 全程 | 0.10 | 0.15 | 0.20 | 经验占优 | 预算通过 |
|---|---:|---:|---:|---:|---|---|
| steady64，fast / NGM6 | 30 / 30 | 25 / 0 | 30 / 0 | 30 / 0 | 是 | 是 |
| steady64，quick / Jansen–Held | 30 / 30 | 26 / 21 | 30 / 30 | 30 / 30 | 是 | 是 |
| margin64，wave / NGM6 | 30 / 15 | 14 / 0 | 22 / 0 | 27 / 0 | 是 | 是 |
| pressure，wave / NGM6 | 39 / 13 | 16 / 0 | 30 / 0 | 36 / 0 | 是 | 是 |
| pressure，wave / 两层 NGM6 | 39 / 39 | 16 / 0 | 30 / 0 | 36 / 0 | 是 | 是 |
| pressure，wave / 两层 Jansen–Held | 39 / 39 | 16 / 6 | 30 / 27 | 36 / 35 | 否 | 否 |
| late，budget / NGM6 | 30 / 30 | 29 / 0 | 30 / 0 | 30 / 0 | 是 | 是 |
| late，budget / 原版 band | 30 / 30 | 29 / 8 | 30 / 26 | 30 / 30 | 是 | 是 |
| late，edge / 64 步 Jansen–Held 1.63 | 30 / 30 | 29 / 23 | 30 / 30 | 30 / 30 | 是 | 是 |

### 结论的边界

1. 首轮的达标率是在知道成绩后补算的。第二轮在计分前已指定整条曲线和这三个截面。单对方法在轨道独立同分布的假设下，全部阈值的同时 95% DKW 误差上界在 39 条上为 47.40 个百分点，在 30 条上为 54.05 个百分点。不能由样本经验占优推出总体占优。轨道、方法或阈值重复使用也没有额外提供独立样本。
2. `pressure` 在容差 0.15 时，`wave` 与 NGM6 的达标差为 76.92 个百分点，单个截面的配对 95% 区间为 [64.10, 89.74]。在约 0.2122 的数据断点处，达标数之差达 38/39。扣除全阈值误差上界后，该处差值的同时下界仍有约 50.03 个百分点。对同两层 NGM6 也有较高达标率，此时全员都完成，差距全来自精度。
3. 表中 `wave` 对两层 Jansen–Held 在三个截面上都有提升，但另有断点落后 1 条。`pressure` 中按 `wave` 的三项成本上限可容纳的其它 38 个方案，分别有方案达到 28、37、39 条。`late` 中在 `budget` 开销内另有 24 个方案，最好的通过数与 `budget` 在三个截面持平。逐点包络可以更换对手，不能当作单一可部署方案。对某个基线有优势不代表已经赢过所有对照。

| 文件 | 首轮 | 第二轮 |
|---|---|---|
| 全阈值与最坏差距 | [dominance](tables/climate/dominance.csv) | [dominance](tables/sweep/dominance.csv) |
| 三档达标率、精确检验和区间 | [acceptance](tables/climate/acceptance.csv) | [acceptance](tables/sweep/acceptance.csv) |
| 同预算包络 | [frontier](tables/climate/frontier.csv) | [frontier](tables/sweep/frontier.csv) |

运行 `python -B joint.py tables --programs climate sweep` 可由封存的费用和逐起点评分重算。表中 `worst_difference` 和 `best_difference` 的单位为条数，`max_lower` 为比例。个别浮点自助均值比 1 高一个舍入单位，报告按 100% 显示。
