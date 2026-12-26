# 研究路径与证据索引

[第二轮首页](README.md) · [基准和排名审查](LITERATURE-AUDIT.md) · [补频方法先例](PRIOR-ART.md)

## 1　直接受检的基准

- [Jakhar、Guan 与 Hassanzadeh，PRL 136，064201](https://doi.org/10.1103/v28b-5qmp)与[作者手稿 v3](https://arxiv.org/pdf/2509.20365v3)。式 (4) 及[补充材料式 (3)](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf)给出梯度展开，附录 B 式 (5) 确定二维相关。图 2 是离线主目标。表 S1 是域平均传输之比，不能读成局部相关。
- [作者存档 DOI 10.5281/zenodo.17173020](https://doi.org/10.5281/zenodo.17173020) 提供原始涡量，许可为 CC BY 4.0。本项目计算的分数、数值表和可视化切片已经变换，未更改原档。逐个文件的校验值见[清单](experiments/public_dns/data/datafiles.csv)。
- [MATLAB 过滤与粗化](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/tree/0e26edc907a86a10e2617c9d4e31d79ee5788f4f)和[py2d 谱求解器](https://github.com/envfluids/py2d/tree/443b30833babd852add00ddba269eeade3b6dc07)。两套程序的局部传输、Nyquist 和乘积规则差异见[代码核对](LITERATURE-AUDIT.md)。未取得该图的完整原始流水线。
- [Ugliotti 等，JFM 2026](https://doi.org/10.1017/jfm.2026.12342) 的模型另演化 Reynolds 张量。[动态混合模型](https://arxiv.org/abs/2607.27567)另用涡量通量与流函数梯度的局部收缩。不能把这些不同条件的分数填入本表。

## 2　单帧路线

[Bull 与 Jameson](https://doi.org/10.1016/j.jcp.2015.11.037)和[Stolz 与 Adams](https://doi.org/10.1063/1.869867)用于区分可逆滤波与频带截断。对前者可在有限带精确恢复，对后者必须增加假设。[Domaradzki 与 Saiki](https://doi.org/10.1063/1.869334)已经利用非线性来产生未解析的速度。[Abergel 与 Moisan](https://doi.org/10.1007/s10851-017-0733-5)和[Black 等](https://doi.org/10.1109/83.661192)给出恢复高频与稳健梯度惩罚的近邻。

[本项目](COMPLETION.md)具体检验方环上的方向归一化、梯度一步、尾部二次项和两个收支不等式的组合。[先例审查](PRIOR-ART.md)含原始任务、公式差别和反例。[对照程序](experiments/public_dns/controls.py)中外推、平滑总变差、动态高通等都是本地实现或适配。尤其 TV 等幅方案复用了本方法估计的幅度，不代表原文直接提供的 SOTA。

## 3　另外三条理论路线

| 问题 | 直接关联 | 这里新增或验证的部分 |
|---|---|---|
| 可见谱与强迫壳的关系 | [二维能量与拟涡能耗散分布约束](https://arxiv.org/abs/nlin/0201002) | [谱篇](SPECTRUM.md)给出不同时间窗口的可算界与 NGM 越界的具体初值。检查[负分量与投影顺序](experiments/phase/README.md)。 |
| 三元组相位和能量通量 | [二维级联的三元组相位](https://arxiv.org/abs/2605.03049) | [单模相位的可达区间](PHASE.md)与[短时误差界](RADIUS.md)，并报告可触发范围。 |
| 记忆、控制和频率响应 | [GQL 三元组保留](https://doi.org/10.1103/PhysRevLett.116.214501)、[Parish 与 Duraisamy 的动态记忆](https://arxiv.org/abs/1611.02143)、[四模边带](https://doi.org/10.1017/S0022112010000510)、[2026 隐藏储能场预印本](https://arxiv.org/abs/2608.06606)、[Loewner 实现理论](https://doi.org/10.1016/j.laa.2007.03.008) | [记忆方程](MEMORY.md)、[两波误差系数](SEPARATION.md)、[辨识下界](IDENTIFICATION.md)与[四频单极点的严格最坏误差](experiments/two_wave/CERTIFICATE.md)。选定边带在该对称子格内与四对波的 Galerkin 完全相同。 |

跨学科的组合本身不足以证明原创性。文中列出了可核查的推导、消融和反例。
