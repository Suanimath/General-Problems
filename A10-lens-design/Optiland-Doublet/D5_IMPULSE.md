# 用入射坐标表示逐面真实像差

求两片玻璃在正负光焦度互相抵消时的真实像质，可以先去掉完整 d 线传递，再只传播偏离该传递的量。这样做能把大角度折射、次级光谱和高阶项分开。推导适用于首顶点平面或首球面光阑，以下长度单位为 mm。

## 一次球面折射的精确形式

用 $\mathbf p,w$ 表示横向和纵向光学动量。$\mathbf X$ 是真实光线延长到某顶点平面时的交点，记 $\mathbf L=w\mathbf X$ 和 $\Lambda=X_xp_y-X_yp_x$。当面曲率为 $c$，真实折射率为 $n\to m$ 时，令

$$
\mathbf j=\mathbf p+c\mathbf L,\quad
J=|\mathbf j|^2+c^2\Lambda^2,\qquad
\gamma_n=\sqrt{n^2-J},\quad\gamma_m=\sqrt{m^2-J}.
$$

$J$ 来自三维角动量，不能在斜光线中删去第二项。射线打在前向球冠的矢高和横向位置是

$$
t=\frac{c|\mathbf L|^2}{n^2-\mathbf j\cdot \mathbf p+w\gamma_n},\qquad
\mathbf Y=\frac{\mathbf L+t\mathbf p}{w}.
$$

令 $\mathbf Z=(\gamma_m-\gamma_n)\mathbf Y$。折射后 $\mathbf p'=\mathbf p-c\mathbf Z$，$\mathbf L'=\mathbf L+\mathbf Z$，在下一段距离 $d$ 中则有 $\mathbf L_{\rm next}=\mathbf L'+d\mathbf p'$。这些是几何恒等式。

d 线折射率记为 $n_0,m_0$。设 $q=(m_0-n_0)/n_0$。一侧为空气，另一侧为玻璃，真实玻璃折射率 $N$，d 线值 $N_0$，$\chi=(N-N_0)/(N_0-1)$。把折射分成线性项和余项 $\mathbf Z=q(\mathbf L+\mathbf R)$。对正向或反向的玻璃界面都可用同一个无大数相减的表达式

$$
\begin{aligned}
C&=\frac{n_0(1+\chi)}{(n+\gamma_n)(m+\gamma_m)}
\left(1+\frac{N+1}{\gamma_n+\gamma_m}\right),\\
\mathbf R&=\left(\chi+\frac{|\mathbf p|^2}{n+w}+CJ\right)\mathbf Y+t\mathbf p .
\end{aligned}
$$

验证只需代入 $n-w=|\mathbf p|^2/(n+w)$ 和 $n-\gamma_n=J/(n+\gamma_n)$。这些公式要求前向且无全反射。虚拟夹层的两侧都可能是玻璃，需要回到未约分的式子。

## 传回入口只需两个方向差

设 d 线近轴矩阵在折射前为 $(a,b;u,v)$，折射后为 $(a,b;u',v')$。在每个面前，用下面的等式定义当前等效输入 $\widehat{\mathbf x},\widehat{\mathbf s}$

$$
\binom{\mathbf L/n_0}{\mathbf p}=
\begin{pmatrix}a&b\\u&v\end{pmatrix}
\binom{\widehat{\mathbf x}}{\widehat{\mathbf s}}.
$$

对 $q\mathbf R$ 带来的增量 $(q\mathbf R/m_0,-cq\mathbf R)$ 左乘折射后的逆矩阵，利用行列式为一，得到

$$
\begin{aligned}
\omega&=u'/m_0-u/n_0,\qquad \eta=v'/m_0-v/n_0,\\
\widehat{\mathbf x}&\gets \widehat{\mathbf x}-\eta\mathbf R,\qquad
\widehat{\mathbf s}\gets \widehat{\mathbf s}+\omega\mathbf R.
\end{aligned}
$$

两行系数就是两条 d 线基光线在折射面上的近轴斜率变化。自由传播在 $(\mathbf L/n_0,\mathbf p)$ 上恰好是距离除以 d 线折射率的矩阵，不引入任何额外余项。若初始光束在顶点平面光阑上的坐标为 $\mathbf x$、方向为 $\mathbf s$，则初态为 $(\cos\theta\,\mathbf x,\mathbf s)$。若光阑位于首球面，还要在第一分量上减去该点矢高乘 $\mathbf s$。

d 线近轴焦面处的矩阵为 $(0,f;-1/f,D)$。因此末面出射动量和真实高斯像面交点为
$$
\mathbf p_e=-\widehat{\mathbf x}/f+D\widehat{\mathbf s},\qquad
\mathbf X_G=f\widehat{\mathbf s}/\sqrt{1-|\mathbf p_e|^2}.
$$

这一步仍然包含全部真实球面折射。求离焦和去质心时使用全场、三色共用的单一像距。

## 色差的分离

取 $\mathbf X_0=a\mathbf x+b\mathbf s,\ \mathbf P_0=u\mathbf x+v\mathbf s,\ \mathbf j_0=\mathbf P_0+n_0c\mathbf X_0$。将色散偏移和孔径、视场平方当作同阶量。$\mathbf R$ 的首项是
$$
\chi\mathbf X_0+
\left(\frac{|\mathbf P_0|^2}{2n_0}+\frac{|\mathbf j_0|^2}{2m_0}\right)\mathbf X_0+
\frac{c}{2}|\mathbf X_0|^2\mathbf P_0 .
$$
用 $\omega$ 对前两面求和，记这两面的 $(\omega a,\omega b)$ 之和为 $(L_1,L_2)$，前后片相对部分色散分别为 $P,Q=(n_d-n_C)/(n_F-n_C)$，各取相应玻璃。用[逆解](D5_QUINT.md)的 $Z_0=Z/V_2,\ U_0=U/V_2$，四个面的首项色差在 $\widehat{\mathbf s}$ 中精确写为
$$
t_\lambda(Z_0\mathbf x/f+U_0\mathbf s)
+\mathbf1_{\lambda\ne d}\frac{Q-P}{V_1}(L_1\mathbf x+L_2\mathbf s),
\qquad(t_F,t_d,t_C)=(1-Q,0,-Q).
$$
在给定两项色差的曲线上，第一项的组合不随弯曲变化，第二项仍取决于前片和两种玻璃的部分色散。更高阶的折射和各面之间的非线性耦合保留在 $\mathbf R$ 中。

## 数值检查

[独立实现](d5_impulse.py)在抽到的 267 个可追迹处方与光阑组合上和逐面求交、向量 Snell 代码对比。全光束残差的二范数误差除以原残差范数与 0.02 中较大者，最大为 $3.01\times10^{-12}$。最优共同像面位移差不超过 $1.14\times10^{-13}$ mm。[结果](runs/d5_impulse.json)包括两种前光阑的能量分解。

在当前最佳设计的切平面光阑下，仅取各面 $f\,\omega_i\mathbf R_i$ 的去质心分量，按评分平方根的单位，四个二范数约为 0.489、55.491、51.294、4.420。去掉首项后第二、第三面仍各有约 11.923 和 11.625。最终整机平方根仅约 0.0656。各面分量的方向与交叉项对结果至关重要。把一个面的贡献单独最小化，或者忽略高阶交叉效应，都可能破坏这个抵消。

