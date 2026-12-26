# 直接改进闭合项 · 用隐藏模能产生的作用约束求解器右端

[第二轮首页](README.md) · [非零记忆中心](MEMORY.md) · [有限步动力学](DYNAMICS.md)

**推荐优先评估本篇。** 输入是同一个当前低模场、一个已有闭合和有依据的未解析涡量上界。输出是校正后的低模非线性右端，可进入时间积分器。无需等待下一帧真值。我们把不可见模的共同相位留在一个真实向量里，避免为每个切口分别假设最坏的小尺度状态。

## 1　从何取得隐藏状态上界

沿用[谱篇](SPECTRUM.md)的反滤波坐标，$w=P_L\omega$ 是给定的真实低模涡量，$\zeta=P_H\omega$ 是未知部分。写 $\mathcal K$ 为涡量到速度的 Biot–Savart 算子，$N(v)=-\mathcal K v\cdot\nabla v$。这里 $N$ 输入、输出都是涡量坐标。已知 $q_+=\min_{k\in H}|k|^2>q_f$ 时，

$$
D_H=\tfrac12\sum_{k\in H}(1-q_f/|k|^2)|\zeta_k|^2
\ge\tfrac12(1-q_f/q_+)\|\zeta\|_2^2 .
$$

若真实总矩满足 $D\le b$，例如[式 (S2)](SPECTRUM.md)的起点界或全时间有界解的 $b=0$，那么

$$
\|\zeta\|_2^2\le H^2:=\frac{2(b-D_L)}{1-q_f/q_+}. \tag{F1}
$$

若还有总涡量上界 $Q$，可与 $Q^2-\|w\|_2^2$ 取小。若右侧为负，当前输入与假设不符，必须报告不一致，不能把上界设成零来制造改进。给定初始高模上界时可直接用它，无须假设单壳外力。以下也允许独立给出高模中心 $\zeta_0$ 和半径 $H$，使 $\|\zeta-\zeta_0\|_2\le H$。式 (F1) 本身只给零中心。

## 2　分清可计算项和真正未知项

令 $v=w+\zeta_0$，$a=\mathcal Kv$。给定基线输出 $\widehat n$，它是反滤波后的**总非线性项**，包含已解析对流和所用 SGS 模型。对 NGM 由[式 (S6)](SPECTRUM.md)给出。线性阻尼和外力另算。定义

$$
n_0=P_L N(v),\quad \widehat r=\widehat n-n_0,\quad
r^*=P_L[N(v+\xi)-N(v)],\qquad
\xi=\zeta-\zeta_0,\quad \|\xi\|_2\le H . \tag{F2}
$$

当 $\zeta_0=0$，$n_0$ 已含所有低低相互作用的精确滤波贡献。在反滤波坐标把完整 NGM 应力再加到 $n_0$ 会重复计入它们。输出应为 $n_0+r_{\rm new}$，再乘 $g_q$ 返回求解器坐标。

## 3　信号处理中的伴随计算与鲁棒控制中的最坏情形

对任意给定的实低模测试函数 $\chi$，考虑标量 $\langle\chi,r^*\rangle$。选择 $\chi=-P_R(-\Delta)^{-1}w$ 得跨 $R$ 的能量流出改变量，$\chi=-P_R w$ 得拟涡能流出改变量。一般方向可直接针对整个涡量右端的误差。

引入对称矩阵场和高模速度算子

$$
S_\chi=-\operatorname{sym}\nabla(\nabla^\perp\chi),\quad
\mathcal K_H=\mathcal K P_H,\qquad
b_\chi=\mathcal K_H^*(S_\chi a),\quad B_\chi=\mathcal K_H^* S_\chi\mathcal K_H .
$$

由 $\langle\chi,\operatorname{curl}F\rangle=-\langle\nabla^\perp\chi,F\rangle$，$F=-P_{\rm div}\nabla\cdot(u\otimes u)$，分部积分且利用 $\nabla^\perp\chi$ 无散，得到 $\langle\chi,N(\omega)\rangle=\int u^\top S_\chi u$。积分使用归一化面积。展开两次项，

$$
\langle\chi,r^*\rangle
=2\langle b_\chi,\xi\rangle+\langle\xi,B_\chi\xi\rangle . \tag{F3}
$$

因此，取 $\sigma_\chi\ge\operatorname{ess\,sup}_x\lambda_{\max}(S_\chi(x))$ 非负，有

$$
\boxed{\langle\chi,r^*\rangle\le U(\chi):=
2H\|b_\chi\|_2+\frac{H^2}{q_+}\sigma_\chi .} \tag{F4}
$$

这一上界的线性项使用所有共享相位的合成系数后再取范数。对于 $\chi$ 和 $-\chi$ 分别计算即可得到双侧区间。无需假设高模随机、相互独立或服从高斯分布。

**低成本计算。** 单个 Fourier 项的对称张量为 $k$ 与 $k^\perp$ 的对称外积乘 $\chi_k$，其算子范数为 $|k|^2|\chi_k|/2$。所以 $\sigma_\chi=\tfrac12\sum_{k\in L}|k|^2|\chi_k|$ 是安全选项。只看有限网格点最大值而不给点间误差不安全。对零中心，$S_\chi a$ 只含 $|p|\le2K$，$b_\chi$ 等于其高频带经过 Biot–Savart 伴随后所得。细网格更大时仍只需低模乘积，需无混叠地保留整个乘积带宽。若用粗上界 $\|b_\chi\|\le\sigma_\chi\|a\|/\sqrt{q_+}$，可省去该乘积但可能失去触发。非零中心时带宽须相应扩展。

## 4　直接修改右端并给出下界

令 $W$ 是当前低模实坐标上的对称正定矩阵。用正交实 Fourier 坐标，或用全谱实内积计及共轭。$W$ 应保持这一实空间。取非零 $\chi$，定义

$$
\ell=(\langle\chi,\widehat r\rangle-U(\chi))_+,\qquad
r_{\rm new}=\widehat r-\frac{\ell W^{-1}\chi}{\langle\chi,W^{-1}\chi\rangle}.
$$

若 $n^*=P_LN(w+\zeta)$，则

$$
\boxed{
\|\widehat n-n^*\|_W^2-\|n_0+r_{\rm new}-n^*\|_W^2
\ge\frac{\ell^2}{\langle\chi,W^{-1}\chi\rangle}.} \tag{F5}
$$

证明是展开平方并代入 (F4)。选择 $W=\operatorname{diag}(g_q^2)$ 对应实际过滤涡量右端的平方误差。按 $g_q^2/q$ 加权则对应过滤速度右端。对于单一 $\chi$，投影同时把该方向的误差平方至少降低 $\ell^2$。后续再处理其他方向时，整体 $W$ 误差的证书可累加，前面单个方向的保证要复查。

**第一个测试方向**　令 $D_r=\|\widehat r\|_W$。若 $D_r>0$ 取 $\chi=W\widehat r/D_r$，此时分母为一。校正只需把 $\widehat r$ 乘 $\min(1,U(\chi)/D_r)$。固定方向后记 $b_0=\|b_\chi\|_2,\ c_0=\sigma_\chi/q_+$。只要

$$
0\le H<H_{\rm crit}
=\frac{D_r}{b_0+\sqrt{b_0^2+c_0D_r}},
$$

就有严格改善。两项系数都为零时临界值取无穷。$D_r=0$ 则直接保留。此条件对所有允许的非零高模相位同时有效。$H$ 大时不会简单地把模型项清零。

**一个直接对照 NGM4 与 NGM6 的非空情形。** 用[谱篇的三模](SPECTRUM.md)，$\zeta_0=0$。$a_0$ 模的基线与精确低低非线性之差为

$$
-\epsilon_m(8s) C_{a_0}\overline{w_{b_0}w_{c_0}}\ne0 .
$$

这与 $\nu$、$B$ 是否高于谱篇第 5 节的阈值无关。因而两个模型的 $D_r$ 都严格为正。选任意可信的 $H$ 小于两个临界值的较小者，对同一低模输入和**任意**满足该上界的真实高模，(F5) 都是严格正的。即使存在隐藏能量也有这个结论。它是对瞬时非线性右端的比较，不是把模拟输出的未知高模设成零。

## 5　更紧但更昂贵的共同约束

以下取有限 Fourier–Galerkin 细空间。在单个球形约束下，真实支撑上界等于一个信赖域子问题

$$
U_*(\chi)=\inf_{\lambda>\max(0,\lambda_{\max}(B_\chi))}
\big[\lambda H^2+b_\chi^\top(\lambda I-B_\chi)^{-1}b_\chi\big] . \tag{F6}
$$

这是经典[单一二次约束的强对偶](https://www.princeton.edu/~aaa/Public/Teaching/ORF523/ORF523_Lec12.pdf)。直接配方可见任一可行 $\lambda$ 都给上界。内部最优乘子满足 $\|(\lambda I-B_\chi)^{-1}b_\chi\|=H$，代回达等。若极小值位于奇异边界且有限，则 $b_\chi$ 正交于该零空间，取伪逆解，有必要时沿最大特征空间补足半径。若乘子为零，允许球内最优。$H=0$ 单列，支撑为零。

**有限成本的加固**　若线性系统仅得到近似解 $p$，令 $A=\lambda I-B_\chi$，已证 $A\succeq\delta I$，$\delta>0$。可取 $\delta=\lambda-\sigma_\chi/q_+$。以 $e=b_\chi-Ap$ 配方，

$$
b_\chi^\top A^{-1}b_\chi
=2b_\chi^\top p-p^\top Ap+e^\top A^{-1}e
\le 2b_\chi^\top p-p^\top Ap+\|e\|^2/\delta .
$$

与 (F4) 取最小仍然安全。不得把一个可行隐藏样本产生的最大值当作上界。

### 为什么不用互相独立的三元组？

将 (F2) 中残差写成 $L\xi+\mathcal Q(\xi\xi^\top)$。所有可能残差的**凸包**精确等于

$$
\left\{Lz+\mathcal Q(X):
\begin{pmatrix}1&z^\top\\z&X\end{pmatrix}\succeq0,\
\operatorname{tr}X\le H^2\right\}. \tag{F7}
$$

证明。提升集合有界闭凸。若其中某极点秩为 $r\ge2$，在其列空间内有 $r(r+1)/2\ge3$ 个对称扰动自由度。保持左上角和下块迹只施加两个线性等式，因此存在非零扰动。取足够小的正负幅度仍半正定，和极点性质矛盾。秩一时 $X=zz^\top$，故极点对应真实球内状态。线性映射与取凸包可交换。

由此得到三种预算档位。便宜的 (F4) 给外半空间，(F6) 给精确支撑，(F7) 的投影给整个凸包上的最坏改善最优解。最后一种需要高模维度平方级矩阵，通常只适合理论对照。凸包元素可以是多种真实状态的统计混合，不保证单场可实现。对平方损失差而言，目标真值仅线性出现，取凸包不改变最坏值。加入多个椭球等额外限制后不能直接沿用秩一结论。

## 6　方法的边界

- 同一个低模状态下的改进可用于先验比较。若当前低模是自主滚动估计，(F5) 只与给定该状态的相容延拓比较。与原 DNS 参考轨道比较还需计入低模误差，见[记忆篇](MEMORY.md)。
- 若真实隐藏模恰为零，直接用 $n_0$ 就是正确非线性。因此不能声称对所有允许真值都严格优于精确低低重构。它是必要的竞争基线。
- 原始 SGS 可能恰在可行集内，证书为零。方法不会识别所有错误，也没有把回传一概视为错误。额外反滤波和乘积不可免计。
- 地转项、非周期边界、非均匀网格、欠采样混叠、涡量不等同速度旋度的离散法需要重推。
