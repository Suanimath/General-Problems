# 扩展时间统计

2026-12-26 15:40 UTC。已经得到 `transport/extended` 的[时间统计](results/transport/extended)，发现部分总量漂移与能谱优劣不同，`whole` 未评分。新方法尚未完成开发。使用[同一计分办法](PLAN.md)描述下面的窗口，三者均为 \(64^2\) 从 0 到 499，99–499 计分。

| 组别 | 全员 | 已锁定主方法 | 真实逐帧统计 |
|---|---:|---|---|
| `halo/reserve` | 30 | [halo](../halo/REGISTER.md) | `match/reserve` |
| `cascade/next50` | 50 | [ladder](../cascade/REGISTER.md) | `li50/next50` |
| `li50/next50` | 50 | [ladder](../li50/REGISTER.md) | 公开新 50 成员 |

轨道和输入校验全通过才允许共享真实逐帧统计。`li50` 的真实逐帧统计只来自独立解压的评分阶段。模型输出仍用各自的独立记录。相同轨道上的重复程序与其他方法不算成更多样本。不得用描述性时序表现改变主裁决。
