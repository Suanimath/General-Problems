# 预留轨道的两项描述性扩展

2026-12-26 14:28 UTC。`transport/extended` 正在积分，`match`、`reserve`、`deviator`、`alternating` 均未开始正式预测。原先的 [时间统计方案](PLAN.md)保持原样。为了核查新求积是否只在平均谱上接近，额外对以下两个预留轨道窗口作同一套时序测量。均属描述统计，不改变各组主检验，不纳入多组重复推断。

| 窗口 | 主方案 | 起点 | 计分时段 |
|---|---|---:|---:|
| [deviator/reserve](../deviator/REGISTER.md) | vector | 0 | 99–499 |
| [alternating/reserve](../alternating/REGISTER.md) | color | 0 | 99–499 |

与 `reserve/reserve` 是相同 30 个样本。程序先核对 `match/reserve` 的评分锁及 30 条原始参考哈希、初值哈希、编号。只有完全一致时才复用该组已核验的真实逐时刻统计。逐方法通过三窗口均值核对后，进行原有 Wasserstein 距离、结构函数、标准差和漂移计算。仍按实际共同完成者列示，失败数另报。
