# 二维湍流大涡模拟 · 从带外重建到长期预报

**2026-12-27 00:39（北京时间）暂停计算。** 代码与已完成结果按实验分目录，首要评价是同一初值、相同物理时长内的长期统计精度、失效率和实际成本。大部分方法可以从一张滤波涡量场自主推进。

[结论与限制](experiments/transport/README.md) · [离线复核及暂停位置](REPRODUCE.md) · [第一阶段理论](../README.md) · [文献复核](LITERATURE-AUDIT.md) · [强对照检索](experiments/challengers/README.md) · [交互页面](evidence.html)

## 已经测得什么

下表比较同一批内两种方法都完成的轨道。长期主误差为时间平均后第 1–32 壳能谱的自然对数差均方根，越小越好。完成率分母包含所有起点。计时也包含失败成员，均为共享的 RTX PRO 4500 上交错分块实测。

| KF256，64²，单帧粗初值 | 共同完成 | 对照 → `strip` 的主误差 | 误差降幅 | 完成数，对照 → `strip` |
|---|---:|---:|---:|---:|
| [验证档 1–39，241 个档距](experiments/transport/results/extended/decision.csv)，优化 NGM6 | 13 | 0.317704 → 0.064843 | 79.59% | 13 → 39 |
| 同一验证窗，Jansen–Held | 14 | 0.100347 → 0.064430 | 35.79% | 14 → 39 |
| [公开测试，全 499 个档距](experiments/transport/results/whole/decision.csv)，优化 NGM6 | 15 | 0.32104 → 0.06185 | 80.73% | 15 → 30 |
| 同一测试窗，原版 `band` | 8 | 0.10782 → 0.06254 | 41.99% | 8 → 30 |

[验证窗预登记](experiments/transport/RESERVE.md)的两项联合判据均通过。公开测试窗与早期开发结果有重叠，作为长窗复核。原版 `band` 在 30 个测试起点的同步总耗时约 138.77 秒，`strip` 为 50.27 秒，下降 63.77%。[完整成本](experiments/transport/results/whole/cost.csv)另列设备计时和等效实 FFT，[摊销表](experiments/transport/results/whole/amortized.csv)另计标定与启动。

**不能据此宣称长期全面超过 SOTA。** 同样启用保护的 NGM6 和 Jansen–Held 在两组也都完成全部轨道。部分[时间漂移指标](experiments/temporal/README.md)对 `strip` 不利。删去显式带外重建的 `flux` 在 30 条上的平均对数谱差为 0.03762、同步耗时 41.38 秒，两项都优于 `strip`。对手、置信区间、保护触发和代价见[完整比较](experiments/transport/README.md)及[跨阈值可靠性](experiments/reliability/README.md)。

## 其他基准

| 任务 | 完成范围 | 适用边界 |
|---|---|---|
| [Jakhar 等的局部能量传输](experiments/public_dns/README.md) | 四工况共 80 帧，`band` 的相关系数 0.920108，同实现 NGM6 为 0.786754 | 离线逐帧相关 |
| [Case 1 短窗滚动](experiments/rollout/README.md) | 20 个起点，`band` 窗口平均动能谱误差约 3.491×10⁻⁶，LL 约 1.045×10⁻⁵ | 物理时长 0.25 |
| [Mosaic v0.4.0](experiments/mosaic3/README.md) | 64² 前向任务，同卡复测 Exponax 与 `octagon` 的终点速度相对误差中位数为 20.29% 与 8.29% | 三个公开起点，T=4，未向官方榜单提交 |
| [Case 1 高雷诺数长窗](experiments/transport/results/viscous/) | 31 个配置 × 20 个起点已封存，55 次失效。原 `band`、`strip`、优化 NGM6 都完成 20 条，分别约 291.42、49.10、301.62 秒 | T=50。1024² 独立参考只有 12 条完成，全组精度尚未计分 |

## 如何阅读代码

1. [物理方程](experiments/climate/DESIGN.md)、[单层补频](COMPLETION.md)、[时间推进与扫掠](experiments/sweep/DERIVATION.md)、[单次平流](experiments/transport/MODEL.md)和[折叠外带](experiments/transport/FOLD.md)说明 `band` 到 `strip` 的变化。
2. [CUDA 入口](experiments/gpu/README.md)、[同一初值长期比较](experiments/climate/README.md)、[低预算复验](experiments/sweep/README.md)、[第三轮完整轨道](experiments/transport/README.md)按研究顺序阅读。CPU 与 GPU 分开计时。
3. [第二次独立计算](experiments/transport/independent/README.md)与原程序核对轨道、计时、保护和评分。[离线页面](evidence.html)适合下载后用浏览器查看第一、二轮对照与公开快照。第三轮与暂停位置以本页及各组文件为准。
4. [四变换分解](experiments/deviator/DERIVATION.md)、[交替求积](experiments/alternating/CHECKS.md)、[带外记忆](experiments/halo/MODEL.md)、[双通量模型](experiments/cascade/DERIVATION.md)、[空槽复用](experiments/endpoint/analysis/README.md)、[响应估计](experiments/response/BOUNDARY.md)处于不同开发阶段。仅完成推导、合成校验或标定的方案均未列作长期基准成绩。
