# A10 · 多片光学镜头逆向设计

**[Optiland 三题换机接手，从这里开始](START_HERE.md)** · [工作台](optics_lab/GUIDE.md) · [理论](optics_lab/DESIGN.md) · [GPU 实验结果](optics_lab/RESULTS.md)

Windows Codex · [首次接手](neural-inverse-design/CODEX_START.md) · [后续续接](neural-inverse-design/CODEX_RESUME.md)

[RESTORE 运行与验证记录](L04/restore50/mac-partial/README.md) · [神经网络逆向设计调研](neural-inverse-design/README.md) · [科研任务书](neural-inverse-design/RESEARCH_PROMPT.md)

[十题索引](../README.md) · [原始问题](../atlas.md#a10) · 检索截至 2026-12-24 · 下表为文献调研，部分实测另列

[12 个无需实物实验的具体问题](QUESTIONS.md) · [成绩与成本对照表](benchmarks.csv)

[复现成本与超越机会](COST.md) · 新增 LensArena、设计库成本和制造验证边界

**结论**　镜头自动设计的前沿分成从零生成、可制造性和面向视觉任务的联合设计。能查到明确重复次数的参照是 [Yang 等，Nature Communications，2024，表 1](<https://vccimaging.org/Publications/Yang2024DeepLens/Yang2024DeepLens.pdf#page=3>)。2026 年已有新结果，但未找到统一规格、材料库和公差分布下的公开总榜。

## 同规格对照

原文采用 80.8° 视场、F/2.0、4.5 mm 的设计任务，每组 20 次随机初始化。表中 RMS 光斑尺寸以 μm 计，覆盖 256 个视场，仅统计无自交的设计。数值越小越好。

| 论文中的配置 | 无自交比例 | 平均 RMS | 最佳 RMS |
|---|---:|---:|---:|
| dO⁵ | 0% | — | — |
| 加课程学习 | 40% | 16.70 | 13.23 |
| 加正则项 | 100% | 22.19 | 19.04 |
| 两项并用 | 100% | 17.52 | 14.34 |
| 两项并用并加权重掩模 | 100% | 15.74 | 12.50 |

只加课程学习的平均值来自 8 次有效设计。单按这列排名会忽略另外 12 次失败。最后一行的 100% 只说明这 20 次通过自交检查，无法推算批量生产良率。

## 更新的研究与公开资源

- [2026 年 SVD 引导的混合优化](<https://pubmed.ncbi.nlm.nih.gov/42972741/>)涉及 Qcon 非球面、制造约束和专利镜头对照。[焦度匹配与曲率削减](<https://opg.optica.org/ao/abstract.cfm?uri=ao-65-24-8210>)报告五项任务。两者都值得作为自动设计参照，跨处方比较时需重新核对规格。
- [Task-driven lens design](<https://pubmed.ncbi.nlm.nih.gov/41845831/>)关注固定网络的下游任务性能。[联合镜头与目标检测设计仓库](<https://github.com/gffrct/joint-lens-design>)提供相邻任务的代码和数据说明。检测精度和裸镜光学质量应分开报告。
- [LensNet](<https://lvsn.github.io/lensnet/>)基于 80 种结构的 150 个参考设计，按有效焦距、光圈数和半视场生成初始处方，涉及可见光 C、d、F 谱线。网页提供生成入口，未确认完整训练处方可批量下载。
- [DeepLens](<https://github.com/vccimaging/DeepLens>)提供镜头文件、追迹和示例脚本。[Optiland](<https://github.com/optiland/optiland>)可用于读取与分析设计。两者都是软件资源，未规定统一隐藏测试集。

## 验证边界

比较需固定片数、视场全角或半角、像面尺寸、总长、玻璃目录、非球面自由度和渐晕限制。RMS 光斑无法替代指定空间频率下的全场 MTF。公差良率还需要加工与装调误差分布、补偿自由度、抽样次数和验收阈值。设计耗时应包含失败重启和后续精修。
