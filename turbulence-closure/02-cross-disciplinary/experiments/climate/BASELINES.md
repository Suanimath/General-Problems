# KF256 长期滚动的可重评基线

2026-12-26。目标是在相同硬件、相同物理时长和算力上限下，从单帧高斯滤波涡量开始预报。这里给出文献与可移植的方程，没有新跑基线。**优先增设全局 Leith、Jansen–Held、逐步指数滤波和预算内加密的裸谱求解器。** 这四项可以分开检验耗散、能量回传、数值滤波及额外算力的价值。若预算足够，再加动态 Leith、SDMM-2 和带演化应力的 NGMR。

## 1　同方程的证据有多近

[验证轨道核查](../kf256/validation/README.md)支持 $[0,2\pi)^2$ 周期域、$\nu=10^{-3}$、线性拖曳 $0.1$、速度强迫 $(\sin 4y,0)$，即涡量强迫 $f=-4\cos4y$。这里的 Re=1000 使用 $1/\nu$ 的标度。两个存档之间约为 $0.999279$，比较时所有方法都需走完同一物理时长。

| 工作 | 真正可比的部分 | 排名的限制 |
|---|---|---|
| [Dresdner 等，§3.4、§4.5](https://arxiv.org/pdf/2207.00556#page=6)与[附录 B](https://arxiv.org/pdf/2207.00556#page=17) | 同方程，包括 $32^2$、$64^2$，用谱法、滤波与学习修正比速度和短期相关 | 参考为 $2048^2$，16 个样本，预热 40，预报 30。采用谱截断及指数滤波，与本处高斯目标有别 |
| [van Gastelen 等，Computers & Fluids 311，§5.4](https://www.sciencedirect.com/science/article/pii/S0045793026000708) | 同方程，$64^2$ 滚动 500 时间单位。SKEW 低中波数谱表现好，SMAG 高频表现有竞争力，部分网络失稳 | $2048^2$ DNS 预热 25，用交错网格、面平均及衰减流训练。按[公开版](https://ir.cwi.nl/pub/36288)的数据说明，未找到能直接载入本任务的 SKEW 权重 |
| [Kochkov 等，PNAS 2021](https://doi.org/10.1073/pnas.2101784118) | 强迫 Kolmogorov 流的学习型离散和计时先例 | 基准为有限体积离散。文中的加速倍数不能套给本地谱程序 |
| [Mosaic 的多求解器实测](https://docs.pasteurlabs.ai/projects/mosaic/latest/results/ns-2d-kolmogorov.html) | JAX-CFD 与 Exponax 等，$32$ 至 $256$ 多档，包含 GPU 计时 | $\nu=0.002$，$1024^2$ 参考，3 个初值，窗口 4。适合核对计时口径 |

尚未找到同时满足 KF256 同一批未来真值、$N=32,64$、$\Delta_F=4\pi/N$、相同单帧输入、长期统计及相同算力的公开排名。即便重评下列全部方法，结论也应限于实际参评的方法与成本范围。

## 2　先做无需训练的低成本对照

令 $h=2\pi/N$，$K=N/2$，$q=|\boldsymbol k|^2$，$\Delta_F=2h$，$g_k=\exp(-\Delta_F^2 q/24)$。可见频带为 $|k_i|<K$，去零模。输入 $w=\bar\omega$，带内 $W_k=w_k/g_k$。以下采用[本地 LL 的约定](DESIGN.md)，先推进

$$
\dot W=-P[u(W)\cdot\nabla W]-(\nu q+0.1)W+f+D,\qquad w_{\rm out}=gW.
$$

$P$ 表示去混叠后截取可见频带。若在 $w$ 坐标推进，外力必须取 $gf$，附加项取 $gD$。令 $M_j=\sum_{k\ne0}q^j|W_k|^2$，使用正向归一化的 Fourier 系数，实半谱内部列计两次。

**全局 Leith 与 Jansen–Held。** 按 [Guan 与 Hassanzadeh，JFM](https://doi.org/10.1017/jfm.2026.12056) 的[式 (2.5)–(2.7)、(3.7)、(3.13)](https://arxiv.org/pdf/2504.09670#page=3)写成右端项

$$
D_{\rm L}=-\left(\frac{h}{\pi\sqrt A}\right)^3\sqrt{M_1}\,qW,\qquad
D_{\rm JH}=\gamma\left[-q^2+C_B\frac{M_1}{M_0}q\right]W,\qquad
\gamma=\frac{(h/\pi)^6 (A/2)^{-3/2}\sqrt{M_2}}{1-C_B/\ln K}.
$$

零场置零。采用原文 $C_B=0.95$。为避免用目标谱标定，建议预先指定 $A=2$，依据是[多数算例的估值](https://arxiv.org/pdf/2504.09670#page=6)。这是可见原始谱上的迁移版本，取原文 $k_c=\pi/h=K$。原工作用高分辨率谱估计 $A$，还依赖近各向同性及 $k^{-3}$ 标度。把 $h$ 换成 $2h$ 会大幅改变黏性。每级只加标量归约与谱乘。JH 对动能 $M_{-1}/2$ 和拟涡能 $M_0/2$ 的变化率贡献分别为 $-\gamma(1-C_B)M_1$ 和 $-\gamma(M_2-C_B M_1^2/M_0)$，由 Cauchy–Schwarz 都非正，允许低频回传。此性质只约束连续时间。[py2d 的另一实现](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/eddy_viscosity_models.py#L86-L108)用局部模长取均值，与上述均方根系数不同。

**指数谱滤波。** 参照 [Dresdner 等 §3.4](https://arxiv.org/pdf/2207.00556#page=6)，LL 每个完整积分步后乘 $\exp[-6(|\boldsymbol k|/K)^{32}]$。这里明确取径向波数、$K=N/2$，是本地移植约定。每个 RK 阶段都乘或每个存档才乘都会改变结果。等效耗散率为 $6(|\boldsymbol k|/K)^{32}/\delta t$，须记下步长。[JAX-CFD 的指数滤波函数](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/utils.py#L137-L151)使用另一归一化和参数。[原生强迫谱求解器](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/equations.py#L130-L220)默认对非线性项做约三分之二截断，单独列成绩并报告有效频带。

**加密谱求解器。** 将同一帧 $W$ 零填充到预算能承担的细格，只允许求解器自己生成新的高频。回到原 $P$ 与 $g$ 后评分。把持久状态数、实际步长、填充与输出转换都算入成本。另列固定 $N$ 组，区分同自由度比较与同时间预算比较。

## 3　更强的闭合对照

**动态 Leith 与 SDMM-2。** [Suresh Babu 等式 (9)–(20)](https://arxiv.org/pdf/2607.27567#page=4)和[式 (31)](https://arxiv.org/pdf/2607.27567#page=8)给出不需要训练的动态混合方式。切换到直接推进 $w$ 的方程，令 $J(w)=u(w)\cdot\nabla w$ 表示左端正号平流项，$\mathcal F(w)=\nabla\cdot(|\nabla w|\nabla w)$。令 $\mathcal P_d$ 为 NGM4 的额外右端项

$$
\mathcal P_d(w)=-\partial_i\left[\frac{d^2}{12}\partial_j u_i\partial_j w+
\frac{d^4}{288}\partial_{jm}u_i\partial_{jm}w\right].
$$

取 $d=\Delta_F$，测试算子 $T$ 用[附录 A 的宽度 $2d$](https://arxiv.org/html/2607.27567)。用域平均求

$$
L=J(Tw)-TJ(w),\quad H=\mathcal P_{2d}(Tw)-T\mathcal P_d(w),\quad
M=8\mathcal F(Tw)-T\mathcal F(w),
$$
$$
b=\frac{\langle LM\rangle}{\langle M^2\rangle},\qquad
a=\frac{\langle (L-bM)H\rangle}{\langle H^2\rangle}.
$$

非线性右端用 $-J(w)+b\mathcal F(w)+a\mathcal P_d(w)$，不再叠加 LL。**实现前修订。** 早期笔记采用两级固定有量纲 $b$。按[同团队的尺度关系式 (14)](https://arxiv.org/pdf/2508.06678#page=4)，相同无量纲 $C_\ell$ 对应 $b=(C_\ell d)^3$，测试级取 $8b$。正式移植采用上式；另一种解释只用于[敏感性校验](dynamic/README.md)。仅取 $a=0$ 即为动态 Leith。应记录退化分母、是否裁剪、更新频率和两套尺度的 FFT 开销。论文采用相同高斯宽度比例，但在 $128^2,512^2$、$\nu=4\times10^{-5}$ 等条件下测试，其长期拟涡能梯度表现需在此重测。

**静态 Smagorinsky。** [van Gastelen 等连续式 (21)–(22)](https://www.sciencedirect.com/science/article/pii/S0045793026000708)可移植为给 $w$ 增加 $\mathrm{curl}\,\nabla\cdot[(C_s h)^2\sqrt{2S:S}\,S]$，$S=(\nabla u+\nabla u^\top)/2$。注意其离散式 (23) 把可变系数放在散度外，未包含 $\nabla\nu_t$ 项。[原文衰减流校准](https://www.sciencedirect.com/science/article/pii/S0045793026000708)在 $32,64$ 取 $0.23,0.22$。若实现显式乘 $2S$，应把系数除以 $\sqrt2$。可参考 [Julia 的流场示例](https://github.com/agdestein/IncompressibleNavierStokes.jl/blob/b932054441a5c14709ae1407d71b2527200ab176/examples/Kolmogorov2D.jl)与[涡黏模型代码](https://github.com/agdestein/IncompressibleNavierStokes.jl/blob/b932054441a5c14709ae1407d71b2527200ab176/src/eddyviscosity.jl)。谱移植须与原交错网格版本区分。

**NGMR。** [Ugliotti 等 JFM](https://doi.org/10.1017/jfm.2026.12342)的[在线式 (3.12)–(3.15) 与附录 E](https://arxiv.org/html/2602.15743v2)适合单帧初始化。取无迹对称 $R(0)=0$，$A_{ij}=\partial_j u_i$，$I=\|A\|_F$，动量附加项为 $-\nabla\cdot(\tau^{\rm NGM4}+R)+D_u$。积分两个独立应力分量

$$
(\partial_t+u\cdot\nabla)R=AR+RA^\top-(S:R)\mathrm{Id}+\nu\nabla^2R
-\tfrac14 IR+\frac{d^6}{6912}\|\nabla\nabla^2 u\|_F^2 S+D_R,
$$
$$
D_u=\frac{d^5}{20736}(R:R)^{1/4}\nabla^6u,\qquad
D_R=\frac{d^6}{1728}I\nabla^6R.
$$

若改用原文齐次式 (3.7)，零应力会始终保持为零。[作者批处理入口](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/Papers/Ugliotti_JFM_2026/Generate_Data/Batch_Runs/Batch_NGMR.py#L57-L111)调用的 [`LES_w_TR`](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/subgrid_models.py#L2380-L2539)用 $0.15\sqrt2\,I$ 衰减，空间平均的隐式六阶耗散，动量系数是 $d^5\langle(R:R)^{1/4}\rangle/6912$，还滤波部分生成项。应明确选择论文版或固定代码版。原 F4 使用 $\sin(4x)\sin(4y)/2$、$\nu=10^{-6}$、拖曳 $0.05$，在线宽度 $6\pi/N$，与 KF256 有明显差距。

## 4　同预算的判据

- 用同一 GPU、精度、批量、输入输出频率和物理窗，预热后同步计时，单报编译、初始化与峰值显存。至少列每单位物理时间的端到端耗时及误差随预算的变化。配置与预算上限在验证集选定。失败快的程序不享受时间优势。
- 短期单报涡量相关首次低于 0.95 的时刻和相对误差。速度相关、涡量相关及 [NGMR 式 (3.16)](https://arxiv.org/pdf/2602.15743v2#page=16)的最大范数归一化分数需分列。长期去掉统一预热窗后，在相同 $gP$ 上比动能、拟涡能、$\langle|\nabla w|^2\rangle/2$、平均分壳谱及高波数尾部。记录失稳时间、保护触发和未完成轨道，给出配对轨道差和不确定区间，不把连续帧当独立样本。
- 另列需要外部学习或高分辨率校准的工作，例如 [Kostova 与 Guan 的在线谱涡黏反演](https://arxiv.org/pdf/2610.12170#page=7)。其 $1024\to64$、Re=20000 的谱系数依赖标定，不能拿 KF256 测试未来值估计。
