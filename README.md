# General Problems · 跨学科研究问题库

Windows Codex · [首次接手](A10-lens-design/neural-inverse-design/CODEX_START.md) · [后续续接](A10-lens-design/neural-inverse-design/CODEX_RESUME.md)

二维湍流 LES · [主要结果和代码](turbulence-closure/02-cross-disciplinary/README.md) · [长期仿真对照](turbulence-closure/02-cross-disciplinary/experiments/transport/README.md) · [复核与暂停状态](turbulence-closure/02-cross-disciplinary/REPRODUCE.md)

收录 **395 个研究问题**，围绕数学、物理与工程方法在医疗、工业、城市、天文和环境等领域的应用。每题附研究或数据入口，并列出可比较的指标和验证限制。

## 浏览问题

- [没有实验室时的选题清单](NO-LAB.md) · 27 个理论与算法题、54 个仿真题。[全部 395 题筛查表](verification.csv)可按验证条件筛选。

- [跨领域选题与公开基准](atlas.md) · 265 题，包括初选 A01–A83、专项调研 F01–F09 和扩展 B001–B173。
- [多学科交叉选题](interdisciplinary.md) · C001–C130，另有 15 条跨领域研究线索。
- [下载交互式问题库](https://raw.githubusercontent.com/Suanimath/General-Problems/main/index.html) · 将页面保存为 `index.html` 后用浏览器打开。可离线搜索全部 395 题，按领域、证据类型和算力用途筛选。外部文献和数据链接需要联网。

## 优先考察的十个问题

[第一梯队四题的复现成本与超越机会](REPRODUCTION.md) · 排料、拓扑优化、粉末衍射、漏水定位

以下为选题建议，侧重能否独立验证、计算成本和跨领域复用。**点击题名进入专项调研，点击编号回到原条目。**

十份报告分别整理截至 2026-12-24 可查的领先结果（SOTA）、公开数据与访问条件、评测协议和证据缺口。表中最后一列是原题希望衡量的指标，部分公开基准只覆盖其中一项或相邻任务。

| 编号 | 问题 | 主要比较指标 |
| --- | --- | --- |
| [A81](atlas.md#a81) | [工业异形材料切割与排料](A81-irregular-nesting/README.md) | 固定订单下的耗材、切割长度、求解时间 |
| [A10](atlas.md#a10) | [多片光学镜头逆向设计](A10-lens-design/README.md) | 成像质量、加工公差下的良率、设计时间 |
| [C101](interdisciplinary.md#c101) | [从回声重建三维空间](C101-room-reconstruction/README.md) | 反射面位置误差、回声匹配准确率 |
| [A21](atlas.md#a21) | [机械结构拓扑优化](A21-topology-optimization/README.md) | 同等用料下的柔度、不可行率、复核耗时 |
| [C094](interdisciplinary.md#c094) | [粉末衍射反推晶体结构](C094-powder-diffraction/README.md) | 真实谱前 K 个候选的结构命中率 |
| [C062](interdisciplinary.md#c062) | [街区布局与微气候优化](C062-urban-microclimate/README.md) | 同等排放和风况下行人高度的污染物浓度 |
| [C018](interdisciplinary.md#c018) | [从步态反演膝关节内部载荷](C018-knee-contact-forces/README.md) | 相对测力假体的内外侧载荷误差 |
| [F01](atlas.md#f01) | [长期超声监测中的探头漂移与结构损伤](F01-guided-wave-monitoring/README.md) | 每月误报、首次损伤发现延迟 |
| [F02](atlas.md#f02) | [利用过往维修记录定位地下漏水](F02-water-leak-localization/README.md) | 固定召回率下的巡查管长、经济评分 |
| [C124](interdisciplinary.md#c124) | [剪纸与可展开结构逆向设计](C124-kirigami-design/README.md) | 成形误差、局部应变、重复展开次数 |

相关方向还包括 [折纸模块的逆向设计](interdisciplinary.md#c126)、[步行热暴露](interdisciplinary.md#c061) 和 [城市树冠覆盖与健康](interdisciplinary.md#c072)。

## 如何解读基准

问题编号对应研究目标。同一数据集可以支持多个问题，395 个条目并不代表 395 个独立数据集。跨领域类比属于待验证的研究假设。

本库整理已发表论文、预印本、竞赛、数据说明及企业案例。所引成绩沿用原文的条件和口径，未独立复跑。比较时需核对数据切分、硬件、计算预算和评价协议。仿真精度、实验表现与实际生产收益应分别评估。
