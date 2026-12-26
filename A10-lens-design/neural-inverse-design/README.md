# 神经网络与镜头逆向设计 · 调研记录

**2026-12-27 · 已暂停**　双高斯离散玻璃与连续几何的同卡对照已保存。[GPU 研究快照](GPU-2026-12-26.md) · [原始分数](research/descriptor/data/GVIEW/scores.csv) · [暂停点](research/descriptor/data/GSTOP/README.md)

**已暂停**　[2026-12-25 研究进度与结果](PROGRESS-2026-12-25.md) · [180 条原评分与独立成像记录](research/descriptor/scores.csv) · [代表处方](research/descriptor/selected.json)

研究进展见 [RESEARCH_STATUS.md](RESEARCH_STATUS.md) · [复现命令](research/README.md) · [交接](HANDOFF.md)


Windows Codex · [首次接手](CODEX_START.md) · [后续续接](CODEX_RESUME.md)

[本地实测](../L04/restore50/mac-partial/README.md) · [评测协议](../L04/EVALUATION.md) · [后续科研任务书](RESEARCH_PROMPT.md)

以下是此前文献调研的归档。数字来自作者，尚未在本项目独立复现。不同测试集合和成功定义不可横向排名。

## 为什么要学习一组候选

同一目标规格 y 可以对应多种结构 x。非线性光学映射 F 下，即便 F(x₁)=F(x₂)=y，两组参数的均值也未必可行。可研究以 p₀ 为结构和材料先验，按 exp(−βL(F(x),y)) 对候选加权的条件分布。对可变长度处方需明确结构概率和结构内连续变量的度量。评估摊销收益时，需要把训练、生成、筛选和物理精修都算入总成本。

## 相关工作

- [RESTORE](https://arxiv.org/abs/2509.23572) 联合搜索离散镜头结构与连续曲面参数。已归档公开 50 mm 示例的部分复现。未复现论文四焦距对比。
- [LensNet](https://lvsn.github.io/lensnet/) 通过 150 个参考设计、80 种结构和三个可见光波长生成起点。玻璃参数可能对应虚拟材料，评估时须说明材料映射。
- [HyperLens](https://arxiv.org/abs/2612.13732) 通过保持设计行为的多样性，探索不同局部极小值。适合作为候选多样性研究的对照。

### LensDesigner 与 LensArena

[论文表 1](https://arxiv.org/html/2609.30450v1#S4) · [项目主页](https://insait-institute.github.io/LensDesigner/) · [实现](https://github.com/insait-institute/LensDesigner)

从 LensLib100K 检索起点，由语言模型协调修改、物理优化与评估，将经验积累到技能库。LensArena 共 120 题。完整流程需要模型接口、授权的 Windows Zemax OpticStudio 和 ZOS-API。检索及本地精修可单独运行。

| 方法 | 简单/中等/困难成功率 (%) | 成功样本平均 RMS (µm)，顺序相同 |
|---|---|---|
| LensNet | 50 / 39.3 / 30 | 3.89 / 8.99 / 7.99 |
| QGSO | 25 / 22.7 / 13.3 | 24.2 / 17.7 / 11.1 |
| DeepLens | 4.2 / 1.5 / 0 | 29.6 / 41.1 / 缺失 |
| GPT-5.2 上下文基线 | 33.3 / 27.3 / 26.7 | 52.68 / 90.85 / 112.4 |
| LensDesigner + Gemini 3 Flash | 87.5 / 83.3 / 80 | 3.7 / 7.5 / 12.7 |
| LensDesigner + GPT-5.2 | 87.5 / 83.3 / 66.7 | 6.5 / 6.9 / 14.8 |
| LensDesigner + Qwen3-32B | 75 / 75.8 / 70 | 4.9 / 8.2 / 7.8 |

成功阈值随任务难度变化。三个视场的 RMS 仅统计达标设计，不能忽略失败率。论文未与 RESTORE 同条件比较。

### ProtoLens

[模型卡](https://github.com/optiland/protolens/blob/main/MODEL_CARD.md) · [作者基准](https://github.com/optiland/protolens/blob/main/docs/benchmarks.md) · [推理包](https://pypi.org/project/protolens/)

自回归 Transformer 提议结构，条件流匹配生成连续参数，结合可微光线追迹、Adam、目录玻璃匹配与 LM 精修。模型少于千万参数，权重约 35 MB。范围为旋转对称球面、无穷远物体、F/0.95–16、半视场 2°–80°、1–18 片。

作者封闭评测共 247 个查询，两个采样种子取均值。网格原始候选有效率 43.0%，至少有一个有效解的规格占 98.0%，留出集成功率 97.6%。50 mm、8 候选、单线程 CPU 预热后快速模式 25–27 秒，标准模式 96–100 秒。前者无同等质量保证。成品公差及量产能力未验证。
