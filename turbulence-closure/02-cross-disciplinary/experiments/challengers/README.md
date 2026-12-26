# KF256 可部署强对照增补核查

检索截止 2026-12-26 UTC。只查论文、作者仓库、对象清单与 HTTP 响应头。此项文献核查没有下载权重或数据，没有运行外部代码，没有读取项目成绩。沿用[既有清单](../reserve/RIVALS.md)和[补充文献](../halo/precedents/README.md)。**优先实测 Google LC，建议同时保留 EPD。没有证据表明它们已在本项超过 LI。**

[本地协议](../cascade/REGISTER.md)要求从一帧 $64^2$ 涡量出发，方形带 $|k_i|<32$，乘 $G=\exp[-(4\pi/64)^2|k|^2/24]$。速度强迫 $(\sin4y,0)$，$\nu=0.001$，阻尼 $0.1$。独立演化 $499H\simeq498.64$ 物理单位，$H=570\pi/1792$。[主指标](../climate/PLAN.md)先逐轨对 99 至 499 档的滤波动能壳和取梯形均值，再对第 1–32 壳取对数差均方根。同步墙钟、设备时间、等价实 FFT 三项分别比较。若对手本来用 [Yi He 数据](https://doi.org/10.5281/zenodo.14801580)训练，须先排查[本地留出成员](../cascade/HOLDOUT.md)是否进入预训练。它属于原发布者的训练档案。

## 已有单帧部署入口

[Kochkov 等，PNAS 2021](https://doi.org/10.1073/pnas.2101784118)的[图 5 与附录 D](https://arxiv.org/pdf/2102.01010#page=6)比较同强迫 Re=1000 的多次训练。作者认为 LI 总体最好，LC 接近，纯网络结果较依赖初始化。指标包括涡量相关跌破 0.95 的时间、$k^5 E(k)$ 绝对误差、速度越界，不能直接给出上面的排序或 499 档失效率。

[官方推理 notebook](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/notebooks/ml_model_inference_demo.ipynb)为 LI、LC、EPD 各取同一时刻的两个速度分量，读取模型保存的步长。对照[强迫配置](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/jax_cfd/ml/physics_configs/kolmogorov_forcing.gin)和 [GCS 公共对象目录](https://storage.googleapis.com/storage/v1/b/gresearch/o?prefix=jax-cfd/public_models/&fields=items(name,size,generation,md5Hash,crc32c,updated))，两个新增对象 HEAD 均返回相符的字节数。下表为对象元数据。

| 固定版本 | 字节 | GCS CRC32C，Base64 | 计算特点 |
|---|---:|---|---|
| [LC](https://storage.googleapis.com/gresearch/jax-cfd/public_models/LC_ckpt.pkl?generation=1635548258133164) | 751291 | `p7d2+Q==` | 数值求解器给出 $u^*$，再用 $u^*+\mathrm{LC}(u^*)$ 修正。两通道输出 |
| [EPD](https://storage.googleapis.com/gresearch/jax-cfd/public_models/EPD_ckpt.pkl?generation=1635548258120952) | 2197724 | `WDDvuA==` | 编码、处理、解码后预测加速度，计入外力。隐藏特征仅在单步内使用 |

复测沿用 [LI 的面通量映射、输出旋度和监测](../learned/README.md)，仅带内去高斯，不用细网格面值。按主线另核的 $\delta t=0.007012483601762931$，$H/\delta t=142.5$，奇数档对相邻整步观测取平均，总计 71,108 次原生推进。令 $w=(64/96)^2\log64/\log96$，输入输出需 $(2+2\times499)w=404.96$ 次 $96^2$ 实变换等价量。若每步另有压力和双速度隐式扩散的 6 次实变换，总量为 173,181.65。实际次数须按各自编译图核验。纯卷积也要实测时间。保留原生精度并单列双精度移植。权重须静态核对张量，不能直接执行公开 pickle。

## 尤值得补上的低开销物理模型

**Jansen–Held 加 Smagorinsky 强度（JHS）。** [Guan 等，Physical Review Research](https://doi.org/10.1103/mnbm-3g56)的[式 (3) 之后](https://arxiv.org/pdf/2409.04985#page=6)与[八组系数汇总](https://arxiv.org/pdf/2409.04985#page=9)给出两种闭合。当前多系数 JH 对应 JH-Leith（JHL）。可把原文跨工况的近似值 $C_{\rm JHS}=0.215,\ C_B=0.95$ 固定搬来。无需本地训练，常数来自其他流动的 EKI 拟合。

沿用[本地 JH 的坐标](../climate/BASELINES.md)，$W=\bar\omega/G$，$q=|k|^2$，$M_j=\sum_{k\ne0}q^j|W_k|^2$，$h=2\pi/64$。对 $\dot W$ 每级加

$$
D_k=\gamma\left[-q^2+0.95\,q\,M_1/M_0\right]W_k,\qquad
\gamma=(0.215 h)^4\sqrt{M_0}.
$$

零场令 $D=0$。取[py2d 应变模](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/eddy_viscosity_models.py#L52-L83) $|S|^2=2S:S$，周期无散给出 $\langle2S:S\rangle=\langle|\omega|^2\rangle=M_0$。这是域平均恒等式。网宽用原文的 $h$，误用观测滤宽 $2h$ 会把 $\gamma$ 放大 16 倍。JHL 用 $(0.32 h)^6\sqrt{M_2}$，两者比例随状态改变。半离散能量变化率 $-0.05\gamma M_1$，拟涡能变化率 $-\gamma(M_2-0.95M_1^2/M_0)\le0$。这些恒等式不保证离散长期稳定。

可用同一 $96^2$ 去混叠平流、同一个时间积分器和步长，替换标量系数即可。每级仍为 4 次实变换加两项标量归约，可去掉 $M_2$。例如每档 48 个五级步，499 档非线性合计 $499\times48\times5\times4=479040$ 次，另计输入输出与实际监测。对低成本多步法也要给对手同样的数值加速选项。原作强迫、黏度与滤波不同，建议将这项列为参数迁移对照。

## 两种 KF256 的原文是否支持直接重评

**MENO v2，2026-05-29。** [式 (1)–(3)、表 3–4](https://arxiv.org/html/2604.06881v2#S3.SS3)确有从单个粗初值递推的形式。FNO 或 UNO 在低分辨率滚动，MeanFlow 每档重建细场。$64\to256$ 的 MENO-UNO 在 8 条测试轨上报告 PSDD $5.16\times10^{-6}$。短期指标只用最初 20 帧，PSDD 用 180 帧。[附录 D](https://arxiv.org/html/2604.06881v2#A4)逐帧去均值、二维功率归一到 1，比较逐点差。把所有振幅乘二几乎不改变它，却使本项各非空壳的对数差达到 $\ln4$。

- [式 (21) 与附录 C](https://arxiv.org/html/2604.06881v2#A3)写 Re=1000、$\sin(ny)$、70 条各 180 帧和 JAX-CFD，未明确 $n$、拖曳、粗化核与物理档距。附录指定的 Figshare 文件 39181919 和 [BaratiLab 仓库](https://github.com/BaratiLab/Diffusion-based-Fluid-Super-resolution/blob/a802a4b11e3b577b8d8c3f415cb8f9e75b373400/README.md)标为高分辨率真值的链接相同。后者的[原论文式 (10) 后](https://arxiv.org/pdf/2211.14680#page=15)给出 $-4\cos4y-0.1\omega$，但写 PyTorch $2048^2\to256^2$、40 条各 320 帧、档距 $1/32$。两种描述间缺少可核对的转换，不能据链接替 MENO 指定物理档距。
- 原文每帧约 0.030 秒，提速相对多步扩散解码器。按[表 11](https://arxiv.org/html/2604.06881v2#A5.SS2)的 FNO 版本，若每档一次 7 层、84 通道的普通正逆谱卷积，则仅骨干约 $499\times7\times84\times2w=237642$ 个等价变换，另付细网格解码和回投。此估计不适用于 UNO，也未证明一帧就是 $H$。

**MeLISA v2，2026-07-27。** [§5、表 2](https://arxiv.org/html/2605.05540v2#S5)取真实的两帧 $256^2$ 上下文，每次生成 4 帧。[附录 G.2](https://arxiv.org/html/2605.05540v2#A7.SS2)写 70 条各 320 帧，Re=1000，也没有给出可对齐的强迫波数、线性拖曳与物理间隔。使用真实第二帧会泄漏未来。自行推进第二帧属于需计费的新适配，仍需确认网络所需分辨率和步长。

- [附录 F.4–5](https://arxiv.org/html/2605.05540v2#A6.SS4)的 PSDD 按半径向下取整、壳内平均、归一，再对每帧取平均绝对对数差。TKED 比较空间点上的时间涨落方差图。文中写保留 220 个径向箱，但 $256^2$ 的式 (84) 最大箱号只有 181，超出部分如何处理仍需代码核实。
- [图 10 与表 11](https://arxiv.org/html/2605.05540v2)中的 9998 帧是稳定性压力测试，带真值的长期比较为 320 帧。单张 4090 每轨约 6.4–11 秒。如果每帧对应 $H$，还需自举第二帧及 $\lceil498/4\rceil=125$ 次生成，保留单条随机实现并预先固定种子。不可直接用论文单轨时长抵扣同机整批成本。

**可得性。** 查[作者论文页](https://ty-yang3015.github.io/pub/)、[公开仓库](https://github.com/TY-Yang3015?tab=repositories)、两份 v2 与模型索引，未能核到这两套 KF256 可部署权重。[Yi He 等原任务](https://arxiv.org/html/2504.20858v1#S4.SS1)使用细网格和 ME-APE、ME-LRw 等指标。[固定代码树](https://github.com/Hy23333/ChaosMeetsAttention/tree/83983ca3ef85202f3ab6dce713ac6d0b18dce390)仅见 TCF 的 Python 入口，[发布页](https://github.com/Hy23333/ChaosMeetsAttention/releases)未见 KF256 检查点。这里的否定仅限这次查到的公开来源。

## 其他公开模型的筛选

| 模型与来源 | 核实结果和限制 |
|---|---|
| [S³GM，Nature Machine Intelligence](https://doi.org/10.1038/s42256-024-00938-z) | [Zenodo 元数据](https://zenodo.org/records/13925732)列出 371,147,424 字节的预训练压缩包，说明有 `kol_v0`。[训练输入](https://github.com/lzy12301/S3GM/blob/2343293bf627e7b4afc0d63b11ad37ece0919653/trainer/datasets.py#L63-L98)覆盖 Re=1000、波数 4。[示例](https://github.com/lzy12301/S3GM/blob/2343293bf627e7b4afc0d63b11ad37ece0919653/sampler/sample.py#L103-L142)取前 10 帧，不能直接套用。[独立自回归函数](https://github.com/lzy12301/S3GM/blob/2343293bf627e7b4afc0d63b11ad37ece0919653/sampler/utils.py#L433-L501)可以尝试一帧重叠，但后续上下文来自生成量，需检查物理参数通道是否漂移并核准档距。若一档一帧、每块 10 帧，至少 56 块。沿用示例 200 个噪声级，仅预测器就有 11200 次时空网络前向并带梯度回传，另有校正器。适合作扩展实验。 |
| [Cohesion](https://arxiv.org/html/2504.14264v1#S2.SS2) | $256^2\to64^2$、Re=1000、带阻尼。[推理文件](https://github.com/juannat7/cohesion/blob/ddc93297f0742fe9fd5c037118f26152fd0722ec/cohesion/infer/kolmogorov.py#L17-L39)设档距 0.2，预测长 25。[发布代码](https://github.com/juannat7/cohesion/tree/ddc93297f0742fe9fd5c037118f26152fd0722ec)提供训练和评估，未发现可验证的该题预训练权重。 |
| [2026 求解器感知闭合](https://arxiv.org/html/2604.23874v1#A1)与[生成式随机闭合](https://doi.org/10.1016/j.cpc.2026.110341) | 前者用 JAX-CFD、$64^2$、相同 $\nu$ 和拖曳，但强迫是 $2\sin8y$。后者确有[预训练文件](https://github.com/AIMS-Madison/Generative_Closures_Geometry/tree/02e36be11a375454e765436ea7dcbe5c4c35570a/Trained_Models)，[生成器](https://github.com/AIMS-Madison/Generative_Closures_Geometry/blob/02e36be11a375454e765436ea7dcbe5c4c35570a/Data_Generation/2dNS.py#L16-L62)采用单位方域、对角强迫和随机项。 |
| [2026 MSR-HINE](https://zenodo.org/records/20711365)、[NODM](https://arxiv.org/html/2409.08477v1#S2.SS1) | 前者是 Re=4000、$256^2$。后者 $\nu=10^{-5}$、斜向强迫、$128^2$。[第三方复现模型目录](https://huggingface.co/OneScience-Group/NODM-Kolmogorov/tree/eb8dcd98b5741f496ec28fdf0f7ad5323aa69985)只列说明和 Git 属性文件。 |

没有查到同一任务的公开长期算力榜。若要增加外部固定任务，[APEBench 物理 KolmogorovFlow](https://tum-pbs.github.io/apebench/api/scenarios/physical/navier_stokes/)默认 $\nu=0.01$、拖曳 0.1、注入模 4、每档 0.1、20 子步，适合另测迁移。应保留该任务的原生评分。延长时域或改为本地黏度，要单列为新协议。

