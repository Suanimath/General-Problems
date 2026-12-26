# 从流体方程计算通量区间 · 不需要训练样本

[第二轮首页](README.md) · [相位校正如何使用区间](PHASE.md)

使用[能谱篇](SPECTRUM.md)相同的方域和 Fourier 归一化。为使常数可核查，本篇取 $L=\{0<|k|\le K\}$ 为完整圆盘，所有计算均无混叠。$P_L$ 是低模截断，$P_H=I-P_L$，零模始终为零。$P_k$ 是无散投影。$u$ 是细场，$a=P_Lu(0)$ 由起点滤波值除以已知响应得到，$H_0\ge\|P_H\omega(0)\|_2$。若无已知真实起点或误差包络，以下确定性保证不成立。

**目的**　给定初始信息，给出 $h$ 时刻真通量的区间。初始没有隐藏模时，对任何固定保留模，所给复系数圆盘半径为 $O(h^2)$。这比[第一轮](../BOUND.md)通过能量剩余量得到的 $O(h^{3/2})$ 短时界更紧。对非零隐藏初态只保证一般的 $O(h)$ 级别。这里的阶数是区间半径的上界，不是 LES 的全局收敛阶。

## 1　精确起点能知道多少？

速度非线性写作

$$
N_k^u(u)=-iP_k\sum_{p+r=k}(k\cdot u_p)u_r,\qquad
N_k^\omega(u)=ik^\perp\cdot N_k^u(u).
$$

记 $A_k=\|P_{K-|k|<|p|\le K}a\|_2$，$U_0=H_0/K$。由于至少有一条高模参与的低高相互作用必须用到这条边带，

$$
|N_k^u(u(0))-N_k^u(a)|\le L_{0,k}:=
|k|\big(2A_kU_0+U_0^2\big). \tag{R1}
$$

两项分别来自低高交叉项和高高项的 Cauchy–Schwarz 界。此处隐藏上界使用涡量，不把它直接当速度。若 $H_0=0$，起点导数可由低模精确计算。

## 2　用负阶范数避免高频导数放大

对 $0\le t\le h$ 取 $\|\omega(t)\|_2\le Q$，例如采用初始上界加外力涡量范数的时间积分。令

$$
C_0=\left(\sum_{p\in\mathbb Z^2\setminus\{0\}}|p|^{-4}\right)^{1/2},\quad
M=(\nu+\alpha)Q+C_0Q^2+\sup_t\|f_u(t)\|_{\dot H^{-1}} .
$$

常数与 DNS 尺度无关。按 $\|p\|_\infty=n$ 分组，每组有 $8n$ 个格点且 $|p|\ge n$，故 $C_0\le\sqrt{8\sum_{n\ge1} n^{-3}}\le\sqrt{12}$，无需实际求和。

**引理**　$\|\partial_t u\|_{\dot H^{-1}}\le M$。此处 $\|v\|_{\dot H^{-1}}^2=\sum_{p\ne0}|p|^{-2}|v_p|^2$。

证明。黏性项在该范数下为 $\nu\|\nabla u\|_2$，阻尼项至多 $\alpha Q$。设 $b_p=|u_p|$。散度与负阶权重相消，离散 Young 和 Hölder 不等式给出

$$
\|N^u\|_{\dot H^{-1}}\le\|b*b\|_{\ell^2}
\le\|b\|_{\ell^{4/3}}^2
\le\|\,|p|b_p\|_{\ell^2}^2\|\,|p|^{-1}\|_{\ell^4}^2
\le Q^2 C_0 .
$$

各项加和即得。在有限 Galerkin 系统上补零即可。对足够光滑的实场，$\sum_r r|u_r|^2=0$，故

$$
\sum_p |p|^2|u_{k-p}|^2
=\|\nabla u\|_2^2+|k|^2\|u\|_2^2\le (1+|k|^2)Q^2 .
$$

将卷积求导后的两个项分别以 $|p|^{-1}$ 和 $|p|$ 配对，得到

$$
|\partial_t N_k^u(u)|\le L_{1,k}:=2|k| M Q\sqrt{1+|k|^2}. \tag{R2}
$$

固定低模时没有乘上最大细网格波数。接近截止的大 $|k|$ 上界依然可能很宽。

## 3　每个模的复圆盘

记 $q=|k|^2$，$\gamma=\alpha+\nu q$，

$$
D_h=\int_0^h e^{-\gamma(h-t)}dt,\quad
B_h=\int_0^h e^{-\gamma(h-t)}t\,dt
=\frac{\gamma h-1+e^{-\gamma h}}{\gamma^2}.
$$

$\gamma=0$ 时分别取 $h,h^2/2$。以冻结低模非线性为中心，

$$
p_k=e^{-\gamma h}\omega_k(0)+D_h N_k^\omega(a)
+\int_0^h e^{-\gamma(h-t)} f_{\omega,k}(t)\,dt,\qquad
\delta_k=|k|(D_h L_{0,k}+B_h L_{1,k}) .
$$

由常数变易公式、(R1) 和 (R2)，

$$
\boxed{|\omega_k(h)-p_k|\le\delta_k .} \tag{R3}
$$

若外力积分只有近似值，要把其误差上界加到 $\delta_k$。对 $H_0=0$，$L_{0,k}=0$ 且 $B_h\le h^2/2$。若要在高斯过滤后的坐标中使用，中心、半径同乘 $g_q$。不得将滤波坐标下的半径直接当反滤波半径。

### 有限精度或有界起始误差

若起点低模速度只有近似值 $\tilde a$，满足 $\|P_Lu(0)-\tilde a\|_2\le e$，(R3) 的中心使用 $\tilde a$。改用

$$
L_{0,k}=|k|\left[2(\tilde A_k+e)U_0+U_0^2+(2\|\tilde a\|_2+e)e\right]
$$

并将 $e^{-\gamma h}|k|e$ 加入半径。这里前两项来自真实边带，最后一项来自两次低低卷积之差。$Q$ 必须仍是全场上界，可用 $\sqrt{(\|\nabla\tilde a\|_2+Ke)^2+H_0^2}$ 加强迫积分。相邻窗口可将新估计 $\hat w_k$ 的误差上界取作 $|\hat w_k-p_k|+\delta_k$，转回速度后平方求和。这样传播可能很快失去分辨力，不能自行把 $e$ 清零。

## 4　从复圆盘到三阶通量

任意形如 $F(w)=\sum_\tau t_\tau\Re(w_iw_jw_\ell)$ 的保留模观测都满足

$$
|F(P_L\omega(h))-F(p)|\le
\rho_L:=\sum_\tau |t_\tau|
\left[\prod_{j\in\tau}(|p_j|+\delta_j)-\prod_{j\in\tau}|p_j|\right]. \tag{R4}
$$

展开乘积，对所有至少含一项误差的项取绝对值。没有把共享模当成独立随机变量。各项同号的估计保守，但先验有效。对固定有限模集且 $H_0=0$ 有 $\rho_L=O(h^2)$。可用于单三元组、跨切口的已解析能量通量或拟涡能通量。

### 何时可延伸到含隐藏模的真实总通量？

若要估计细场在低模集合 $R\subseteq L$ 上的**总非线性流出功率**，须另加以下项。由高频涡量的输运反对称性，

$$
\tfrac12\frac{d}{dt}\|\omega_H\|_2^2
\le\|\omega_H\|_2\big(\|u\|_2\|\nabla\omega_L\|_\infty+\|P_H f_\omega\|_2\big).
$$

这里 $\langle\omega_H,u\cdot\nabla\omega_H\rangle=0$，且 $\|\nabla\omega_L\|_\infty\le(\sum_{j\in L}|j|^2)^{1/2}Q$。令

$$
H_h=\min\left\{Q,\ H_0+hQ^2\left(\sum_{j\in L}|j|^2\right)^{1/2}
+\int_0^h\|P_H f_\omega\|_2dt\right\},\qquad U_h=H_h/K .
$$

这也在 $\omega_H(0)=0$ 时成立，可用正则化范数取极限。取

$$
A_{k,h}^+=\left(\sum_{K-|k|<|j|\le K}\frac{(|p_j|+\delta_j)^2}{|j|^2}\right)^{1/2}.
$$

把 (R1) 用在终点，真实能量流出
$J_R=-\sum_{k\in R}\Re(\bar\omega_k N_k^\omega(u))/|k|^2$
与保留模三次式的差至多为

$$
\rho_H=\sum_{k\in R}(|p_k|+\delta_k)\big(2A_{k,h}^+ U_h+U_h^2\big). \tag{R5}
$$

拟涡能流出则将每项额外乘 $|k|^2$。总通量区间为 $[F(p)-\rho_L-\rho_H,F(p)+\rho_L+\rho_H]$。若 $H_0=0$ 且初值在这些边带上也为零，则 $U_h=O(h)$，$A_{k,h}^+=O(h)$，真实总通量的半径仍为 $O(h^2)$。初始边带非空时通常只能得到 $O(h)$。

## 5　成本和退化

若已有低模导数，构造圆盘只需每模常数次运算。否则 $N_k^\omega(a)$ 需要一次无混叠低模卷积。边带量可按半径累加。单一最低壳切口的完整三元组数与保留模数同阶。对所有切口显式枚举可能达到模数的平方。通量半径比预测偏差还宽时拒绝更新。若真实观测的是截断后的三次式，不必加入 $\rho_H$，但不能将结果记为总通量精度。
