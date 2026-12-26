# 同初态滚动的方程、协议与复算

[返回结果](README.md) · [主线计算前方案](PLAN.md) · [追加方案及取舍](ADDENDUM.md) · [后续测试预案](HOLDOUT_PLAN.md)

## 文献和代码中的哪些选择能够核对？

[Jakhar、Guan 与 Hassanzadeh 的正文](https://arxiv.org/abs/2509.20365)附录 A、C 和图 4 给出 Case 1 的 $Re=20000$、$\beta=0$、外力波数 $(4,0)$、计算域双周期、DNS/LES 为 $1024^2/128^2$。采用 Fourier 伪谱、对流二阶 Adams–Bashforth、黏性 Crank–Nicolson。式 (4) 和补充材料 III–IV 给出滤波宽度为粗网格间距的两倍，图 S2、S3、S5 对比涡量相关、概率密度和谱。图 S3 标题首行提到的工况与图内标记冲突，本实验采用图内的 Case 1、128² 配置。

以下是本实验对原文未给定事项的选择，均影响能否逐点复现。

- 采用作者 [py2d 提交 443b308](https://github.com/envfluids/py2d/tree/443b30833babd852add00ddba269eeade3b6dc07)，其中[示例第 7–14 行](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/examples/run_solver.py#L7-L14)有 $\alpha=0.1$、$\Delta t=0.0005$ 和高斯过滤外力的选择。示例本身的网格、波数、$\beta$ 取值不同。使用[求解器第 100–141 行](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/Py2D_solver.py#L100-L141)的 $\Delta=4\pi/N$，按[第 286–305 行](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/Py2D_solver.py#L286-L305)取外力符号、阻力后向 Euler 和亚网格项显式 Euler。未声称作者生成这组数据时用了完全相同的步长、外力过滤、去混叠、统计窗口和启动方式。
- [原始数据](https://zenodo.org/records/17173020)只取 Case1-train.mat 的第 0 帧。输入的 HDF5 数据集 Omega 形状为 $(1024,1024,100)$，按最后一维的零下标读取。采用作者 [ij 轴序](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/initialize.py#L95-L140)，转置为内部 $[y,x]$ 约定。FFT 归一化除以网格面积。记录两个强迫波系数实部以防换轴或读错帧。逐列分块与单帧整张读取的初始谱完全相同。这里从一个已发展训练场重新积分，和补充材料的随机初值统计有区别。
- 采用去混叠开关开启时的方形频带 $|k_x|,|k_y|<N/2$，Nyquist 和均值均清零。作者 [JIT 补零输入](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/dealias.py#L303-L363)也去掉 Nyquist，但其另一个[粗化路径](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/filter.py#L215-L276)会保留并对称化部分 Nyquist。这里在每次裁剪时统一清零。作者[对流算子](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/convection_conserved.py#L5-L36)把守恒和非守恒两种形式等权平均。在无散且去混叠的保留输出上两者相同。本实验主算子用负平流，测试另以通量散度复核。

## 方程和时间推进

令 $q=k_x^2+k_y^2$，$\psi_k=\omega_k/q$，零模单列为零。$u=(\psi_y,-\psi_x)$，$N(\omega)=-u\cdot\nabla\omega$，$f=-4\cos(4x)$。DNS 采用 $\nu=1/20000$、$\alpha=0.1$，无闭合。每个 LES 只接收 $W=GP\omega$，$P$ 是同一粗方形截断，$G_k=\exp(-\Delta^2 q/24)$。初始 $W$、$GPf$、时间步数和采样时刻相同。

记 $A=P N(W)$，模型给出的总非线性为 $R$，$S=R-A$。主线为

$$
\frac{W_{n+1}-W_n}{h}
=\frac32 A_n-\frac12 A_{n-1}+S_n+GPf
-\alpha W_{n+1}-\nu q\frac{W_n+W_{n+1}}2 .
$$

初始 $A_{-1}=A_0$。以 $\frac32 S_n-\frac12 S_{n-1}$ 替换 $S_n$ 得全非线性 AB2 检查，取 $S_{-1}=S_0$。裸解和 DNS 的 $S=0$，无需重复两种完全相同的格式。全部乘积都在补零后计算。半步长和全 AB2 的检查走到 $t=1$，主线为 $h=0.0005$ 的 10000 步。

**三个闭合基线和一个无闭合对照。**

1. 裸解用 $R=A$。可见带反滤波取 $w=W/G$，$R=GP N(w)$，先精确计算可见对流再滤回，不估计隐藏模。
2. NGM4 和 NGM6 按 [Gaussian 梯度模型](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/gradient_model.py#L114-L164) 及[六阶项](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/gradient_model.py#L302-L357)实现。$D_{rj}=\partial_x^{r-j}\partial_y^j$，取 $m=2,3$，

$$
R=-P\sum_{r=0}^m\sum_{j=0}^r
\frac{(\Delta^2/12)^r}{(r-j)!\,j!}
(D_{rj}u(W))\cdot\nabla D_{rj}W .
$$

这里包括 $r=0$ 的对流。复用 $\omega=-\nabla^2\psi$ 的导数以少做变换。没有额外涡黏、裁剪或训练。

## 候选的环带与收支

第一版和第二版的定义见[追加方案](ADDENDUM.md)。[修订版 band](HOLDOUT_PLAN.md) 仅改变第二版的动态分母下限。所有状态量均来自当前的 128² 场。环带的物理网格为 $200^2$，补全的非零模只在 $64\le\max(|k_i|)\le67$ 上。计算二次对流时最大输出分量为 134，而 $200-134=66>63$，因此回到可见带的二次项没有混叠。构造环带时的点态有理函数本身并不限带，采用 200² 网格的离散定义，没有声称它的连续版本无混叠。

第二版和 band 中的 $E,Z$ 指解滤坐标下总非线性对动能和拟涡能的瞬时贡献。非零场上 $B>0$ 且 $LA-B=\sum\rho(L-q)|w|^2>0$。加耗散后

$$
E'=E-\nu_c A,\quad Z'=Z-\nu_c B,\quad
LE'-Z'=LE-Z-\nu_c(LA-B).
$$

因此所取 $\nu_c$ 足以令 $Z'\le0,\ LE'\le Z'$，而且是满足这两个条件的最小非负系数。这不约束逐壳正负，也不保证过滤变量上的总动能单调。外力、分裂步进和时间离散均会改变完整收支。物理上的真实小尺度可能有净逆向输送，限制非线性净输入是建模假设。

## 观测量、残差和成本

- $r$ 为最接近 $|k|$ 的整数，和[作者分壳](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/spectra.py#L58-L88)一致。$E_r=\sum_r |W_k|^2/(2q)$，$Z_r=\sum_r |W_k|^2/2$，按完整共轭计数。总量含所有方形频带，谱相对误差用 $r=1,\ldots,64$ 的欧氏范数，并除以参考谱欧氏范数。高频占比用 $r\ge33$。涡量场相对误差按 Parseval，速度场另加 $1/q$ 权，相关系数为去均值涡量的实内积归一化。对照和各候选都只在同一物理时刻与过滤后的细参考比较。窗口平均先积分再求谱距离。
- 每个采样时刻计算末一步离散收支。用 $(W_{n+1}+W_n)/2$ 和相同向量除以 $q$ 分别左乘离散方程即可得拟涡能与动能收支，defect 是左右之差。resolved 和 sgs 是左端时刻与瞬时非线性的功率，nl_step 是中点与离散组合非线性的功率。它们的定义不同。DNS 的 native_E、native_Z 和收支用本原网格，其他统计、谱与 CFL 用统一的过滤场和当前步长。
- 速度计时只含求解器推进，记录 CPU 和墙钟，另记录含诊断的循环墙钟。初值读入、规划及文件输出没有计入每步费用。分次运行会受到机器负载影响，另提供 10 轮随机交错计时，各块先热身一步，再计时 8 步。等变换量试验按 [budget_run.py](budget_run.py) 固定名义计算预算，比较时仍报告实际秒数。
- 单步检查非有限值和超过 $10^4$ 的谱峰值，每次采样检查相对初值增幅超过 100 倍的能量或拟涡能。结果中的“完成”仅表示在所报区间通过这些判据。第 0 帧的短期新生成参照不能替代独立轨道的长期均值。
