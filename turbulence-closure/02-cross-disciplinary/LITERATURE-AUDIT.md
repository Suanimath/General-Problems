# 二维湍流闭合的公开对照与已有工作

检索截至 2026-12-26。参见[公开数据评测协议](experiments/public_dns/PROTOCOL.md)、[记忆模型](MEMORY.md)、[两波比较](SEPARATION.md)、[辨识下界](IDENTIFICATION.md)和[右端校正](FORCING.md)。本页做文献、公式和源码核对，图中读数来自原论文，未在本页运行数值实验。

**可核实的比较目标**是 Jakhar、Guan 与 Hassanzadeh 四个工况上，单帧滤波场对局部跨尺度能量传输 $P_\tau$ 的预测。作者比较的闭合中，NGM6 在这个四工况平均相关指标上最强，图示约为 **0.812**。主文和补充材料还提供了不同的量，即预测与参考的**空间平均传输之比**。两者需分开核对。[PRL 136, 064201 (2026)](https://doi.org/10.1103/v28b-5qmp) · [图 2](https://arxiv.org/pdf/2509.20365v3#page=4) · [补充表 S1](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=3)

检索论文题名、NGM4、NGM6、NGMR、数据 DOI 和引文后，**未找到第二篇同时使用相同四工况、同一测试快照、同滤波和相同局部 $P_\tau$ 指标，且报告超过 NGM6 的论文**。也未找到维护这一任务的公开统一排行榜。检索结果不能证明不存在更优算法。若独立重算取得更高分，可报告“在作者公开测试集、指定输入和指标上超过已核实的论文基线”，附同代码重算值、增幅、成本和未覆盖的竞争者。长期 LES 稳定性、谱误差与其他数据库的排名需要各自的证据。

## 1　恢复原论文的比较条件

### 1.1　按工况对照的原始数值

[主文图 4](https://arxiv.org/pdf/2509.20365v3#page=11)给出物理参数。[作者存档 v1.0](https://doi.org/10.5281/zenodo.17173020)和[代码说明](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/README.md#L61-L70)给出数据入口及每工况 100 帧训练、20 帧测试的划分。下表末两列各按 NGM4 / NGM6 顺序，均取自[补充表 S1](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=3)。

| 工况 | $Re$ | $(k_{fx},k_{fy})$ | $\beta$ | DNS → LES 单边点数 | $P_\tau$ 平均传输比 | $P_Z$ 平均传输比 |
|---|---:|---|---:|---|---|---|
| 1 | 20 000 | (4, 0) | 0 | 1024 → 128 | 0.60 / 0.75 | 0.97 / 0.97 |
| 2 | 20 000 | (4, 4) | 20 | 1024 → 128 | 0.59 / 0.74 | 0.99 / 0.99 |
| 3 | 20 000 | (25, 25) | 0 | 1024 → 512 | 0.69 / 0.85 | 1.00 / 0.99 |
| 4 | 100 000 | (25, 25) | 0 | 2048 → 512 | 0.58 / 0.74 | 0.99 / 0.99 |

平均传输比以 1 为理想值，正比值也可能表示二者都在净回传。主文图 2 的 $P_\tau$ 汇总比为 $0.62\pm0.04$ 与 $0.78\pm0.04$。直接平均表 S1 印出的四行则为 $0.615$ 与 $0.770$。$P_Z$ 列和图 2 的汇总也有小差异。仅凭这些舍入值不能反推精确的快照权重，公开划分与原图是否使用完全相同的帧也未能独立核实。原文未给出生成该表的完整脚本，若两种平均方式有差距，应同时报告“均值之比”和“逐帧比值的平均”，标注分母接近零的情形。

### 1.2　图 2 的局部指标如何读取

[主文第 2 页与附录 B 式 (5)](https://arxiv.org/pdf/2509.20365v3#page=10)的 CC 计算先对一帧二维场作空间去均值，再用两场的空间标准差归一化。作者对测试样本平均，图 2 汇总四个工况。将所有点和时间拼成一次 Pearson 会让高方差帧权重变大。图 1(b) 还取多个相关系数的最小值，不能拿这个最小值充当单独的 $P_\tau$ 相关。

| 图 2 柱图，四工况合并 | $\tau_{12}$ | $P_\tau$ | $P_\tau>0$ | $P_\tau<0$ |
|---|---:|---:|---:|---:|
| NGM4 | ≈ 0.999 | ≈ 0.789 | ≈ 0.658 | ≈ 0.823 |
| NGM6 | ≈ 0.999 | ≈ 0.812 | ≈ 0.659 | ≈ 0.850 |

**复核读图。** 用 Poppler 的 pdftocairo 将[作者 v3 PDF 第 4 页](https://arxiv.org/pdf/2509.20365v3#page=4)的矢量图形读取为 SVG。页面坐标为 612 × 792。零轴 $y_0=186.695312$，FDNS 柱顶 $y_1=138.082031$。总 $P_\tau$ 栏红、橙两柱顶分别为 $148.351562$、$147.199219$。用 $(y_0-y)/(y_0-y_1)$ 读出上表近似值。图注中的误差线不等于独立轨道置信区间。表 S1 没有逐工况局部 CC，也没有局部均方误差。正负分组未核实采用置零还是条件掩码，避免据此给很小的跨方法差异排名。

**主张的边界。** 图 2 的 $\tau_{12}$ 相关接近饱和，局部能量传输仍有明显误差。对预测场加常数或乘正数，Pearson 可以不变而平均传输和均方误差改变。建议同时保留局部相对误差、净传输比、拟涡能指标、逐工况结果和推理用时。NGM2 在二维连续无散速度的同点乘法下有 $P_\tau=0$，常数场 Pearson 无定义，浮点残差的相关也没有物理意义。

## 2　核对闭合与离散实现

取高斯响应 $g_k=\exp(-\Delta_F^2|k|^2/24)$。根据[主文式 (4)](https://arxiv.org/pdf/2509.20365v3#page=3)和[补充材料式 (1) 至 (3)](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=1)，有

$$
\tau^{[m]}_{ij}=\sum_{n=1}^m\frac{(\Delta_F^2/12)^n}{n!}
\sum_{a=0}^{n}{n\choose a}
(\partial_x^a\partial_y^{n-a}\bar u_i)
(\partial_x^a\partial_y^{n-a}\bar u_j),\qquad
P_\tau=-\tau_{ij}\bar S_{ij}.
$$

- NGM2、NGM4、NGM6 对应 $m=1,2,3$，每一阶均包含前面的项。混合导数有重数。高斯宽度为两倍粗网格间距，在边长 $2\pi$ 的方域为 $4\pi/N$。
- 对保留的无混叠配对 $p+r=k$，加上已解析对流后，频域因子为 $T_m(x)=\sum_{n=0}^m x^n/n!$，$x=-\Delta_F^2 p\cdot r/12$。换到反滤波坐标后为 $e^{-x}T_m(x)$，与[谱篇式 (S6)](SPECTRUM.md)一致。仅算应力时应去掉常数项。对涡量右端还需核实移项符号，见 [Suresh Babu 等式 (12) 至 (16)](https://arxiv.org/pdf/2607.27567#page=5)。
- 该比值只恢复保留带内的输入。固定有限波数下的高斯展开不能证明真实 SGS 随阶数无条件恢复。若波数随网格增长为 $O(1/\Delta_F)$，$x$ 可保持 $O(1)$。锐截断带外没有逆，箱式滤波的高阶系数也不同。早期工作已区分可重构的滤波应力与截断损失，见 [Carati、Winckelmans 与 Jeanmart](https://doi.org/10.1017/S0022112001004773)、[Stolz 与 Adams 的近似反卷积](https://doi.org/10.1063/1.869867)及 [Jakhar 等 2024](https://doi.org/10.1029/2023MS003874)。
- [原补充材料第 II 节](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=1)把作者观测到的长期稳定与保留超过约 80% 的 DNS 拟涡能相联系。[原文讨论](https://arxiv.org/pdf/2509.20365v3#page=5)也明确区分了 NGM6 的先验改进与未观察到优势的在线表现。这个分辨率条件是实验观察，不能当成普遍充分条件或线性稳定性定理。

### 2.1　源码中值得单列的差异

| 可追溯代码 | 审核结果及后果 |
|---|---|
| [作者 MATLAB 数据处理](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/scripts/filtering_2D_FHIT.m#L123-L232)、[滤波器](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/eqsdiscovery/filter2D_2D_FHIT.m#L49-L94)、[方形粗化](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/eqsdiscovery/spectralCoarse_square_2D.m#L19-L30) | 高斯滤波与谱粗化分开。选择谱粗化时裁剪方形频带，清零粗 Nyquist 行列。细网格上先作乘积再滤波，减去粗网格上滤后速度的点积。直接按半径裁圆会改变可见输入。 |
| [局部能量传输](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/eqsdiscovery/energyTransfer_2D_FHIT.m#L1-L10)、[应力梯度实现](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/gradient_model.py#L863-L950)、[py2d 离线诊断](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/apriori_analysis.py#L52-L80) | MATLAB 用 $-(\tau_{11}-\tau_{22})\bar u_x-\tau_{12}(\bar u_y+\bar v_x)$。py2d 的 TauGM6 默认对构造应力的乘积去混叠，energyTransfer 默认对最后的乘积不去混叠。这两个选择可独立变化。先投影二次项再乘第三项与直接同点三次积通常不等价。 |
| [拟涡能诊断 MATLAB](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/eqsdiscovery/enstrophyTransfer_2D_FHIT.m#L1-L9)、[py2d](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/apriori_analysis.py#L103-L127) | **符号差异。** 设 $\sigma_i=\overline{u_i\omega}-\bar u_i\bar\omega$，两份代码计算 $-\sigma_i\partial_i\bar\omega$，与“正值表示向带外传输”的收支一致。[补充材料式 (2)](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=1)印成正号。两边同时换号不改变比值、全场相关和误差范数，却会互换正负分组。本文采用代码符号。 |
| [py2d 普通粗化](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/filter.py#L254-L276)、[JIT 粗化](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/filter.py#L551-L570)、[求解器](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/Py2D_solver.py#L107-L144) | 普通分支对 Nyquist 做共轭处理，JIT 分支清零。求解器还可独立选择外力滤波。需记录快照轴向、FFT 归一化、波数、过滤外力和去混叠方案。固定代码版本可追溯公开实现，不能证明原图调用了哪一个分支。 |

## 3　有没有更强的公开对手

把“同一物理问题”“同一个可观测量”和“同一评测”分开。下面按最能影响结论的差异列出最近的直接工作。

| 工作 | 与本任务有直接关系的结果 | 能否替代图 2 的成绩 |
|---|---|---|
| [Ugliotti 等，JFM，2026-12-03](https://doi.org/10.1017/jfm.2026.12342)及[Choi 等，PRE](https://doi.org/10.1103/rdj9-cjm9) | NGMR 在 NGM4 外演化一个 Reynolds 应力张量。JFM 图 2 有相同形式的局部能量通量相关，作者在 F1、F2、F3 上报告优于 NGM4，在线还报告能谱和回传改进。 | **最应重评的增广状态对手。** 先验工况、分辨率和滤波设置不同，比较表中没有 NGM6。式 (3.4) 与 (3.7) 需要额外张量状态。在线附录 A 采用 $\Delta=6\pi/N_{\rm LES}$ 和 2/3 去混叠。[自由衰减试验](https://arxiv.org/pdf/2602.15743v2#page=14)中作者用全分辨场初始化额外张量，附录 E 另测初始化敏感性。用单帧粗场时须给出怎样估计这个张量，或另立有历史输入的比较。[全文](https://arxiv.org/html/2602.15743v2) · [公开代码](https://github.com/cdggt/jax-cfd-sgs/tree/4154804c00753bd54f6b86d3a166f2d4a8435fda/Papers/Ugliotti_JFM_2026) |
| [Suresh Babu、Sadam、Lermusiaux，预印本，2026-07](https://doi.org/10.48550/arXiv.2607.27567) | 动态 NGM4、Leith 和顺序混合闭合并列。SDMM-2 在粗分辨率下改善一些在线统计，结构项占优的方案先验相关更高。 | [表 II、III](https://arxiv.org/pdf/2607.27567#page=12)的高相关分别针对涡量源和 $\sigma\cdot\nabla\bar\psi$。[式 (8)](https://arxiv.org/pdf/2607.27567#page=4)明确指出该局部能量交换与应力收缩相差散度项，另有回传正负号差异。即使空间平均相符也不能用 0.97 或 0.99 作为此处 $P_\tau$ 的分数。 |
| [Guan 与 Hassanzadeh，JFM 2026](https://doi.org/10.1017/jfm.2026.12056)、[集合卡尔曼反演](https://doi.org/10.1103/mnbm-3g56) | 半解析和在线标定的涡黏、回传闭合，是低分辨率下检验长期统计的重要对手。 | [半解析论文补充 S1](https://arxiv.org/pdf/2504.09670#page=10)与[反演论文的数据说明](https://arxiv.org/pdf/2409.04985#page=7)用锐谱截断。相近外力下也要重建高斯基准并对齐标定成本。 |
| [强化学习预测极端事件](https://doi.org/10.1016/j.jocs.2026.103022)、[可微求解器的闭合搜索，2026-11 预印本](https://arxiv.org/abs/2611.16082) | 在二维湍流中通过耦合求解器评估或学习闭合，提供了在线对手。 | [前者](https://arxiv.org/pdf/2603.03351#page=4)侧重长期涡量概率分布及其尾部，[后者](https://arxiv.org/pdf/2611.16082#page=19)研究解谱等在线目标。未核实相同 80 个测试场上的局部传输分数。 |

**本次检索的范围。** 先按 DOI、题名、数据号 17173020 及其概念 DOI 17173019 搜索，再查 [OpenAlex 的 PRL 引文记录](https://api.openalex.org/works?filter=cites:W4414787345&per_page=100&select=title,doi,publication_date)、[Semantic Scholar 的 DOI 引文记录](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1103/v28b-5qmp?fields=citations.title,citations.externalIds,citations.year)和 [DataCite 数据元信息](https://api.datacite.org/dois/10.5281/zenodo.17173020)。检索时前两个入口分别返回 17 和 12 条记录，有大量重叠。又以模型名、二维 LES、局部能量传输、亚格子应力和公开基准为组合词查原文及作者仓库。动态引文索引有收录滞后，不计为两个独立的完整样本。

**替代基准。** 研究在线频谱时可采用 [Pietarila Graham 与 Ringler 的二维谱通量误差比较](https://doi.org/10.1016/j.ocemod.2013.01.004)。研究指定能量或拟涡能统计时，可采用 [tau-orthogonal 论文](https://doi.org/10.1016/j.compfluid.2024.106469)及其[公开数据](https://doi.org/10.5281/zenodo.12750480)。[Ross 等的海洋参数化基准](https://doi.org/10.1029/2022MS003258)使用准地转模型，[Closure Challenge 排行榜](https://github.com/rmcconke/closure-challenge-benchmark)评估 RANS。后两者不能用来替换二维单层 LES 的局部能量传输任务。

### 3.1　能否把高相关解释为辨识了隐藏模

先做一个可由粗场计算的强对照。令 $G$ 表示高斯滤波和规定的粗化，$u=u_L+u_H$ 为真实速度，$u_L$ 由 $\bar u$ 在保留模上除以正响应得到，$Gu_H=0$。相同乘积规则下有恒等式

$$
\begin{aligned}
\tau_{LL}&=G(u_L\otimes u_L)-\bar u\otimes\bar u,\\
\tau-\tau_{LL}&=G(u_L\otimes u_H+u_H\otimes u_L+u_H\otimes u_H).
\end{aligned}
$$

若模型只把第一行近似得更好，不能据此说它恢复了隐藏模反馈。可同时报告局部通量的总分与减去 $P_{\tau,LL}=-\tau_{LL}:\bar S$ 后的残差分数。分母过小时给出残差绝对误差。对零隐藏状态，$\tau_{LL}$ 已经精确。相同思路也见 [Jansen 2026-12 预印本](https://doi.org/10.22541/essoar.15013260/v1)，该文使用双层准地转系统，警示可逆滤波成分和数值误差能影响离线与在线表现。[2026 年 12 月的一项二维对照](https://doi.org/10.3390/computation14120311)还比较了 69 个闭合方案，作者报告在其任务中短时耦合滚动对长期排名更有预测力。

**为什么不能把局部通量分数直接当成动力学改进。** 对任意常对称无迹张量 $C$，将应力换成 $\tau+C$ 不改变 $-\nabla\cdot\tau$，但会给 $P_\tau$ 增加 $-C:\bar S$。这个场的周期空间平均为零，局部值可以很大。反过来，约束涡量右端也没有给任意应力代表的局部传输误差作保证。[右端篇式 (F5)](FORCING.md)的目标、图 2 的局部 Pearson、[谱篇式 (S5)](SPECTRUM.md)的谱距离必须分别验证。

如果确有高模误差球，可直接把校正对象改成局部 $P_\tau$，再重新证明界。固定真实 $\bar S$，设 $u_0$ 为速度中心、$u=u_0+\mathcal K_H\xi$，$G\mathcal K_H\xi=0$。对任意实粗网格测试场 $\chi$，定义 $A_\chi=-G^*(\chi\bar S)$，其中 $G^*$ 是按粗、细各自归一化内积的逐分量伴随。设 $P_0$ 为中心对应通量，则

$$
\langle\chi,P_\tau-P_0\rangle
=2\langle\mathcal K_H^* A_\chi u_0,\xi\rangle+
\langle\xi,\mathcal K_H^* A_\chi\mathcal K_H\xi\rangle .
$$

这是将上面的应力差展开并把 $G$ 移到测试函数上，适用于相同的离散点积约定。由此可按 (F4) 至 (F5) 对通量的加权平方误差做独立比较。它仍需不读测试真值即可给出的可信半径，且不能推出 Pearson 必然上升。仅在离线评分阶段反查真实高模范数，会向预测器泄露信息。

## 4　两条记忆通道在已有方法中的位置

### 4.1　最接近的是四模截断

[Connaughton、Nadiga、Nazarenko 与 Quinn，JFM 2010](https://doi.org/10.1017/S0022112010000510)的[四模方程](https://arxiv.org/pdf/0905.2243#page=3)已经明确保留 $p,r,p+r,p-r$ 及共轭，把两条三元组耦合起来研究 Rossby 波与漂移波的调制不稳定。取无变形半径修正、无 $\beta$ 色散的极限，写成涡量，二次作用与[两波式 (A1)](SEPARATION.md)同构。这里再加入线性阻尼、黏性和规定外力。两条指数核来自对这个有限系统作变易积分。**四模结构、两条边带和指数响应均已有先例。**

对所选 $p=(2,1)$、$r=(1,-3)$，两条边带的平方半径为 13、17。粗圆盘 $10\le K^2<13$ 把两条都删掉，任何无混叠的纯二次瞬时闭合都无法在该子格上生成低模非线性反馈。因而这个例子能区分信息结构，却不能区分 NGM4 与 NGM6 谁更好。把四对模直接做 Galerkin 应给出与 (A1) 相同的演化，是必要的一致性对照。用只含这四对模的参考也不能验证漏模误差。应另用更大圆盘的参考、只留一条边带、静态消去以及同成本加密网格作比较。

真正可单独检验的部分是激励幅度展开中的具体系数 $X_p(\Omega)$、固定低模壳的四次项误差、附带余项的严格比较及其适用域。这里的“阶”指振幅，另有无外力短时的时间阶，均与 NGM 名称中的滤波宽度阶数无直接对应。$\Omega=0$ 时静态消去已经匹配首项，$\Omega^2=\gamma_{13}\gamma_{17}$ 时两条同相响应相等。这两处都适合检验过强的主张。

### 4.2　向一般支撑推广时的近邻

| 既有方法 | 与[记忆篇](MEMORY.md)的关系及可检验区别 |
|---|---|
| [Agrachev 与 Sarychev，二维受控 Euler / NS](https://doi.org/10.1007/s00220-006-0002-8)，[模集合迭代](https://arxiv.org/pdf/math/0507365#page=7) | 用非平行、长度不同的模对生成新模已用于可控性分析。可达性本身不保证某个给定相位的项非零。这里还要记录首次可能的振幅阶 $d$ 和回到目标所需的附加阶 $c$，把 $d+c$ 当作保留的充分规则。未证明它是最小模集。 |
| [Gubinelli 的 NS 树展开](https://doi.org/10.4310/DPDE.2006.v3.n2.a3)、[二次双线性系统的平衡截断](https://doi.org/10.1007/s10444-024-10186-9)、[Volterra 矩匹配与误差界](https://doi.org/10.1186/s40323-022-00236-6) | 非线性响应树、输入可达性和输出可观测性都是已有工具。这里用离散频率支持保留原三元组，保证弱激励系数一致。没有给出全参数域的最优降阶或对任意输入的统一精度。 |
| [Božić、Dwivedi 与 Jovanović，PR Fluids 2026](https://doi.org/10.1103/sgrw-g148) | 对 Navier–Stokes 的谐波受迫响应，已有人逐阶追踪二次相互作用与高阶反馈。该例是壁面剪切流。二维周期受迫构造、可见壳误差的严格分离条件需另证。 |
| [Marston、Chini 与 Tobias，GQL 2016](https://doi.org/10.1103/PhysRevLett.116.214501)，[式 (3)、(4) 与图 1](https://arxiv.org/pdf/1601.06720#page=2) | 标准 GQL 保留三低、一低两高三元组，删除两低一高与三高。式 (M1) 还保留两低一高，故能从零隐藏状态生成二阶边带。只比较“省去高高非线性”会漏掉此区别。 |
| [Marion 与 Temam，非线性 Galerkin](https://doi.org/10.1137/0726063)、[Titi，近似惯性流形](https://doi.org/10.1016/0022-247X%2890%2990061-J) | 以小尺度近似解补低模是成熟方法。$z=\Gamma_H^{-1}SN(w)$ 是冻结低模并省去高模时间导数和进一步耦合的一阶近似。非零频率时，动态模型保留 $(\gamma+i\Omega)^{-1}$ 的相位。胜过这一个静态近似不能排除迭代流形或带历史的形式。 |
| [Hald 与 Stinis，PNAS 2007](https://doi.org/10.1073/pnas.0700084104)、[Stinis 高阶 Mori–Zwanzig](https://doi.org/10.1137/06066504X)、[Parish 与 Duraisamy 动态模型](https://doi.org/10.1016/j.jcp.2017.07.053) | 经典零隐藏初值近似为 $tD_z f(w,0)g(w,0)$，在本项目无隐藏强迫、线性算子分块时化为 $tPL_wQN(w)$。原论文的 Euler 收敛结论不能移植到受迫黏性系统。式 (M2) 对选中状态精确，遗漏的正交动力学没有因此精确恢复。一个公共系数的否证也不能覆盖动态记忆时间和高阶核。 |

[式 (M5)](MEMORY.md)依赖 $4MA_0|\varepsilon|<1$、线性输入支撑已知、零隐藏初值或从无限过去建立的小有界分支。高雷诺数下 $M$ 可很大，宽谱初值也可能占满额外环带。若只在小初值上验证收敛阶，没有证明在四工况实际 DNS 的滤波快照上这些条件成立。

## 5　辨识下界排除了什么

1. **两个频率检验当前场闭合。** [式 (A5)](SEPARATION.md)要求固定参数、在原点三次连续可微、平移等变、线性项已匹配、只看当前低模。两个受迫协议对模型有相同的线性响应幅度，但实际外力幅值随频率变。给模型频率、外力协议、时间导数或历史后，排除结论不再适用。
2. **四个频率检验有理响应。** [Mayo 与 Antoulas 的 Loewner 实现理论](https://doi.org/10.1016/j.laa.2007.03.008)已用差商矩阵刻画有理插值的阶数。[式 (I1)、(I2)](IDENTIFICATION.md)将此方法应用到 $x=\Omega^2$ 的同相系数，直通常数被差商消掉。秩二排除固定的 $c+d/(x+a)$，不能从中推出任意非线性模型至少有两个内部变量。两个共轭波对实际存储四个实数。当阻尼率接近、样本频率过近或高阶余项很大时，应先把系数误差界 $4\eta/\Delta$ 与最小奇异值比较。
3. **相同当前输入、不同过去。** [辨识篇第 2 节](IDENTIFICATION.md)针对允许不同外力历史的两个小周期解，并让当前低模和当前外力相同。最坏误差下界来自两点不可区分性。它不证明在固定外力、固定吸引子或特定测试分布中这些样本以可观概率出现。[Langford 与 Moser 的最优 LES](https://doi.org/10.1017/S0022112099006369)研究给定统计分布的估计问题，[后续最优闭合研究](https://ir.cwi.nl/pub/36949/36949.pdf)亦分析条件均值和剩余误差。最坏情形与平均风险需分别论证。
4. **历史观测可能恢复更多信息。** [Foias、Jolly、Kravchenko 与 Titi 的二维确定模研究](https://doi.org/10.1063/1.4766459)在低模轨迹空间建立确定形式，涉及足够多的模和有界轨道等条件。[MemNO，ICLR 2025](https://openreview.net/pdf?id=o9kqa5K3tB)从部分观测研究历史输入的收益。[Chekroun 与 McWilliams，2026-09 预印本](https://arxiv.org/abs/2608.06606)已在二维及 $\beta$ 平面使用隐藏随机场、增广拟涡能守恒和记忆反馈。它演化随机储存场，本项目保留具体选中 Fourier 模并按真实线性耗散演化。不能把引入记忆或守恒的隐藏状态本身当作首创。

## 6　谱约束、相位和不确定集的来源

**受迫谱。** [Tran 与 Shepherd 2002](https://doi.org/10.1016/S0167-2789%2802%2900391-3)已在[式 (29)、(30)](https://arxiv.org/pdf/nlin/0201002#page=17)中用拟涡能减去强迫壳特征值乘能量，消去单尺度注入。[谱篇](SPECTRUM.md)将它用于滤后有限窗口、起点上界和加权谱误差。对多壳外力必须补偿注入差。整个观测频带都要计入真实壳权，粗分箱中心替代半径平方不保留恒等式。独立论文中的统计反馈还包括 [Ephrati 等的连续数据同化](https://doi.org/10.1103/PhysRevFluids.10.013801)和 [Hoekstra 等的指定统计量反馈](https://doi.org/10.1016/j.compfluid.2024.106469)。后者的[格子 Boltzmann 扩展](https://arxiv.org/abs/2609.32892)亦报告二维流中部分高频振荡。统计量命中不保证全场无伪影。

**相位。** [Benavides 与 Bustamante，2026 预印本](https://arxiv.org/abs/2605.03049)已对二维三元组相位及其概率分布构造级联方向闭合。[相位篇](PHASE.md)可检验的差异是有限步通量区间与保持模幅的具体改法。单模相位同时出现在许多三元组中，命中一个切口可能牺牲其他切口。评测时须区分已解析三元组通量与包含隐藏模的总通量。

**校正。** [Prakash、Jansen 与 Evans 的最优裁剪](https://doi.org/10.2514/1.J061775)已经把应力校正写成最小改动的约束优化问题。它用不允许局部回传的约束抑制不稳定。[式 (F3) 至 (F5)](FORCING.md)的关键区别是给定真实低模及可信高模球后，推导包含全部相容真值的方向上界，允许可实现的回传。若真值属于半空间，加权投影使平方误差不增是[经典凸投影性质](https://doi.org/10.1137/S0036144593251710)。严格下降要有非零越界量。若投影从不触发，界成立但没有观测到改进。

- [式 (F6)](FORCING.md)是单个球约束的信赖域强对偶，可追溯到 [S 引理](https://doi.org/10.1137/S003614450444614X)。给出一个可行的隐藏样本只能给最大值的下界。要认证必须有可靠上界，包含线性求解误差和谱界误差。
- 式 (F7) 在有限维实坐标中只有左上角固定和迹上界两项约束。由 [Pataki 极点秩界](https://doi.org/10.1287/moor.23.2.339)，极点满足 $r(r+1)/2\le2$，故秩为一。取凸包恰好保持所有线性方向的最坏值，不能保证投影后的向量由单个真实高模场实现。加多个椭球后需重证。
- 真实低模、外来观测和自主预测应在结果中区分。用真实历史驱动得到的小半径，不能直接用于已经偏离 DNS 的自主轨道。多个约束依次投影可累加整体误差下降量，但最后一次投影可能重新违反早先约束。要声明联合可行需检查最终结果。

## 7　哪些结果会改变结论

| 发现 | 对外结论应怎样调整 |
|---|---|
| 自写 NGM4、NGM6 与图 2 或表 S1 有明显偏差 | 先核对快照轴向、滤波宽度、Nyquist、投影位置、传输符号和平均权重。仍无法解释时只报告公开数据上的独立重评，不称逐值复现。 |
| 候选高于 NGM6，却与可见带反滤波基线相同或更差 | 仍可量化与有限阶梯度的差距，同时撤回优于直接重构或恢复隐藏反馈的结论。 |
| 高相关伴随平均功率恶化、方差偏差、某一工况退步或明显增费 | 仅报告实际改善的量，列出恶化项。四个工况与连续帧的有效样本量不同。 |
| 改进需使用参考高模、真实当前 Reynolds 张量、协议标签或外部历史 | 分拆输入条件重新比较。只读单个粗场的任务不能接受这些额外信息。 |
| 只有两波小激励、短时真低模输入或单步证书 | 保留限定条件的理论结果。要声称长期 LES 改善，仍需独立初值、足够长的稳定运行、谱和通量、尾部统计以及相同资源下的直接加密对照。 |
