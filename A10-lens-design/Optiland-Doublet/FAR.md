# 前端光阑消色差双片的远端结构和有限波长反解

本支路研究大厚度、长空气隙、弯月形和接近零光焦度的第一片。比赛对双片没有附加总长上限。以下结论借助 3° 主光线和实际 F、C 两线的折射率，给出一类非局部结构的排除条件。它们只约束几何和色散，不能证明任何给定分数已经全局最优。

**主要结果**　前端光阑、负片在前时，在下述假设内有 $g<\frac{(1-q)^2}{4q}(t_2+B_C/\Lambda)$。固定 r2edge 的材料及两色基点后，即使重新分配全部玻璃厚度与曲率，气隙也不超过 6.260 mm，首片 d 线光焦度绝对值至少为 0.0142773 mm⁻¹。[连续邻域包围](runs/far_region.json)还允许基点在指定范围内变化。两条未使用原处方作初值的搜索路线都选出 SCHOTT N-KZFS11 与 SUMITA K-GFK68。[本支路最低分](models/far_equal.report.json)为 0.00430057289418309，与 r2edge 的差距处在浮点噪声内，未超越 [r3focus](models/r3focus.report.json)。

## 适用域与结论

考虑两片球面玻璃，空气间距非负，前片在 d 线单独为负透镜，后片为正。光阑在第一折射面的球面上或其顶点平面上。使用冻结目录及 v2.1.0 规则，包括 12.5 mm 入瞳、3° 真实主光线通过和 F、C 近轴后焦差不超过 0.1 mm。下文额外假定

$$
F_F>0,\qquad F_C>0,\qquad B_F\ge 50\ {\rm mm},\qquad 0.04\le A_C\le2 .
$$

其中 $F_i$ 是整机光焦度，$A_i$ 是单位高度平行光线到达最后一面的近轴高度，$B_i=A_i/F_i$ 是近轴后焦。这些附加假设不能从比赛的 d 线传感器后焦限制直接推出。它们覆盖了[本次检查](runs/far_exclude.json)中 27 份前端光阑、负片在前的空气分隔合格文件。

**结论**　前片在 F、C 两种光下的孤立光焦度仍然为负。F 线在第一片内和空气隙中不能先穿过光轴再返回。在下面定义的符号下，必有

$$
p_C<0,\qquad p_F<0,\qquad 0<q<1,\qquad 0<q b_F<a_F\le b_F .
$$

此前的[有限色差符号条件](SECOND.md)对光焦度不换号及色差项正性作了先验要求。这里在上述明确的前端光阑子域内，利用实光线几何推导出这两项。其他光阑位置、胶合界面、反序材料和超出附加假设的情形不适用。

## 记号和两色恒等式

令四面曲率依次为 $c_0,c_1,c_2,c_3$，前后片轴厚为 $t_1,t_2$，气隙为 $g$，两片的折射率为 $n_i,m_i$。平行光线在三张后续折射面上的高度及出射约化角满足

$$
\begin{aligned}
a_i &=1-t_1 c_0(n_i-1)/n_i,& p_i&=(n_i-1)(c_0-a_i c_1),\\
b_i &=a_i-gp_i,&v_i&=-p_i-(m_i-1)c_2 b_i,\\
A_i &=b_i+t_2v_i/m_i,& F_i&=-v_i-(m_i-1)c_3 A_i.
\end{aligned}
$$

定义 $D_1=(n_C-1)/(n_F-n_C)$，$D_2=(m_C-1)/(m_F-m_C)$，$q=D_1/D_2$。这两个 $D_j$ 使用 C 线分子，不等于通常的阿贝数。以下 $D=t_2 F_C$ 是无量纲后片厚度。再定义

$$
R=A_C/A_F,\quad k=B_C/B_F,\quad \kappa=m_F D_2,\quad
K=1+\kappa,\quad \Lambda=1+D_2(1-k),\quad X=b_C/A_C .
$$

由两色的末面曲率相同，在 $c_3=[m_i(b_i-A_i)/t_2-F_i]/[(m_i-1)A_i]$ 中消去 $c_3$，得到

$$
A_C+\Lambda D=K b_C-\kappa R b_F. \tag{1}
$$

把 $U=(a_F-1)(a_C-1)/t_1\ge0$ 以及
$W=A_F\Lambda+(b_F-A_F)(b_C-A_C)/D$ 代入两色约化斜率和高度的行列式关系，可直接展开得到

$$
p_F a_C-p_C a_F=(p_C a_F+U)/D_1,\qquad
p_C(a_F-q b_F)+U+qF_C W=0 . \tag{2}
$$

式 (1) 消去 $b_F$ 后，$W$ 有两个便于判号的形式

$$
\begin{aligned}
\frac{DW}{A_FA_C}&=\kappa X+(X-K)\,\frac{b_F}{A_F},\\
\frac{W}{A_F}&=\frac{(K-X)\Lambda+K(X-1)^2A_C/D}{\kappa}\\
&=\Lambda\left(1-\frac{\Lambda D}{4\kappa K A_C}\right)
+\frac{K A_C}{\kappa D}\left(X-1-\frac{\Lambda D}{2 K A_C}\right)^2 .
\end{aligned} \tag{3}
$$

因此 $\Lambda>0$ 时，若 $X<K$ 或 $b_F\ge0$，必有 $W>0$。后一种情形在 $X\ge K$ 时使用第一行。第三行还给出一个单独的充分条件 $t_2/B_C<4\kappa K/\Lambda$，不要求两色在后片内的斜率同号。

## 真实通光给出的限制

设 $s=\sin 3^\circ$，则 $0.052<s<0.053$。前端主光线通过第一顶点，到达第二面以前在第一片内的方向正弦为 $s/n_i$。取相对第二面球心的直线垂距，再除以曲率半径，可得第二面入射角正弦的绝对值为 $|1+t_1c_1|s/n_i$。第二面由玻璃出射到空气，故无全反射要求

$$
|1+t_1c_1|s\le1 . \tag{4}
$$

对平面界面上式按极限成立。设 C 线在第二面的高度为 $h_2$，第一片机械半径不小于 $h_2$，故 $|c_0|h_2<1$。球冠在该点的弧矢绝对值不大于 $h_2$，于是 $t_1\le h_2(1+\sqrt{(n_C/s)^2-1})$。因此 $a_C<25$。

[有理数核验](far_exclude.py)逐条检查 1,501 种不同 F/d/C 三元组。对任一玻璃 $1.42<n_C<n_d<n_F<2.21$，$16<D_j<98$，$\kappa>32$，$S=(n_d-n_C)/(n_F-n_C)$ 在 0.1 和 0.5 之间。另有

$$
\frac{n_d n_C}{n_d-n_C}>1+1/s,\qquad
\frac{(n_F-1)(n_F-n_d)n_C}{(n_C-1)(n_d-n_C)n_F}<3 .
$$

由 $B_F\ge50$ mm 和轴色差限制，$0.8<\Lambda<1.2$。这些数仅作保守界。检查程序用 Machin 公式、交错级数和分数运算包围 $s$。

## 第一步　排除 $p_C\ge0$

孤立前片的光焦度除以 $n-1$ 后等于 $c_0-c_1+t_1(1-1/n)c_0c_1$。若 $p_C\ge0>p_d$，必有 $c_0>0,c_1<0$。先说明 $b_C>0$。如果 $b_C\le0$ 而 $A_C>0$，则 $v_C>0$，进而 $b_C<0,c_2>0,c_3<0$。记后片的孤立光焦度为 $w_i$。其传递矩阵右下元素为 $\ell_C=(b_C-D/m_C)/A_C$，故

$$
w_C b_C=F_C-\ell_C p_C>0 .
$$

于是 $w_C<0$。但 $c_2c_3<0$ 使 $w/(m-1)$ 随折射率增大而减小，和 $w_d>0$ 矛盾。

现在 $a_C\ge b_C>0$，而 $p_d<0$ 给出 $a_d<0$ 及 $t_1|c_1|>t_1 c_0/(-a_d)$。由 $a_C>0$ 可知 $-a_d<t_1c_0(n_d-n_C)/(n_d n_C)$，所以 $t_1|c_1|>n_d n_C/(n_d-n_C)$，违反式 (4)。故 $p_C<0$。

## 第二步　排除 $p_F\ge0$

反设 $p_F\ge0>p_d$。这要求 $c_0c_1>0$。若两面均为正曲率，$p_d<0$ 推出 $a_C>a_d>0$。若两面均为负曲率，也有 $a_C>0$。记 $a=a_C,\ b=b_C,\ u=-p_C/F_C,\ P=-p_Ct_1,\ e=U/(-p_C)$。于是 $b\ge a$。由于

$$
1+t_1c_1=\frac{n_C-a+P}{(n_C-1)a},
$$

式 (4) 给出 $a>0.09$。又因 $a_F=a+(a-1)/(D_1 n_F)$，有 $a_F>a/2$。式 (2) 给出

$$
\frac{p_F}{p_C}=\frac{a_F+(a_F-e)/D_1}{a},\qquad
u(a_F-q b_F-e)=qW. \tag{5}
$$

由反设 $e\ge (1+D_1)a_F$。若 $b_F\ge0$，则式 (3) 给出 $W>0$，与式 (5) 矛盾。因此 $b_F<0,\ p_F>0$。由 $A_F>0,F_F>0$ 得 $c_2>0,c_3<0$。后片在 d 线为正，故 $w_C>0$。

**气隙的上界。** 令 $\zeta=1+t_1c_1$。由真实 Snell 折射，C 线主光线在空气隙内相对于光轴的角度为

$$
\beta=\arcsin(s/n_C)+\arcsin(\zeta s)-\arcsin(\zeta s/n_C).
$$

当 $\zeta\ge0$，对反正弦的导数用下界 1，可得 $\beta\ge s(1+P/n_C)/a$。当 $\zeta<0$，有 $|\zeta|<1/(n_C-1)$，导数上界为 1.009。在最后两项之差上应用这个上界，得 $\beta\ge(s/a)[1-0.009(a/n_C-1)]$。两种情况均有 $\beta>0.85s/a$，因而 $\cot\beta<23a$。

将主光线反向延长至第二面的顶点平面，截距非负。对 $c_1\le0$ 这由弧矢符号直接成立。对 $c_1>0$，令 $\gamma=\arcsin(c_1 h_2)$，则截距为 $h_2[1-\tan(\gamma/2)\tan\beta]$，且 $\beta+\gamma\le\pi/2$，仍为正。记主光线在第三面的高度为 $h_3$。因第三面的弧矢不低于 $-h_3$，得到 $g\le h_3(1+\cot\beta)$。同一后片的两个面必须共用机械半径，故 $|c_3|h_3<1$。

由 $b_F<0$ 和式 (1)，$\Lambda D>K b-A_C$，因而 $m_C(b-A_C)/D<m_C\Lambda/K$。使用末面曲率表达式得

$$
gF_C<1.32 A_C(1+23a). \tag{6}
$$

**气隙的下界。** 由 $w_C>0$ 和 $w_C b=F_C[1+u(b-D/m_C)/A_C]$ 得

$$
gF_C=\frac{b-a}{u}>
\frac{b-a}{A_C}(D/m_C-b)>
\frac{(b-a)(30 b-A_C)}{2.66 A_C}. \tag{7}
$$

末项使用 $K-m_C\Lambda>30$ 和 $m_C\Lambda<2.66$，在下面两个分支中 $30b>A_C$。

- 若 $X\ge K$，则 $b>33A_C$。由于 $p/(n-1)$ 是 $1-1/n$ 的仿射函数，且零点位于 d 与 F 之间，目录的比值界给出 $p_F/|p_C|<3$。故 $b-a> a_F/3>a/6$，可保守地用 $b-a>b/9$。式 (7) 的下界大于 $A_C(33/9)(30\cdot33-1)/2.66$，而式 (6) 小于 $1.32 A_C(1+23\cdot25)$，矛盾。
- 若 $X<K$，则 $W>0$。式 (5) 及 $b_F=a_F+(b-a)p_F/p_C$ 给出

$$
0<a_F-e-q b_F=(a_F-e)\left(1-\frac{b-a}{aD_2}\right)-q\,b\,a_F/a .
$$

因 $a_F-e<0$，必有 $b-a>D_2a>16a$，从而 $b>17a$。将式 (6)、(7) 同除以 $a$。后一式下界大于 $16(510a-A_C)/(2.66A_C)$，前一式上界小于 $1.32 A_C(1/a+23)$。即使取 $a=0.09$ 且 $A_C=2$，下界也严格高于上界。

两种情况都排除了 $p_F\ge0$。

## 第三步　排除前片内的近轴折返

已有 $p_F,p_C<0$。要证明 $W>0$，由式 (3) 只需考虑 $X\ge K$ 且 $b_F<0$。这时 $b\ge K A_C>1$，$a_F\le b_F<0$。结合 $p_F<0$ 必有 $c_0>0,c_1<0$。因此 $|p_F|\ge(1+1/D_1)|p_C|$，且 $a<1$。于是

$$
b_F\ge b+\frac{(a-1)/n_F+b-a}{D_1}>b>1 ,
$$

矛盾。所以 $W>0$，进而 $a_F-q b_F>e\ge0$。

若 $a_F<0$，同样有 $c_0>0,c_1<0$，由 $p_C<0$ 还得到 $a<0$。用式 (4) 可得 $P<25(-a)$，故 $e=(1-a_F)(1-a)/P>(-a_F)/25$。另一方面，d 线阿贝数的顺序和目录给出的 $S$ 范围要求 $q-1<0.4/16<1/25$。于是 $a_F-q b_F\le(q-1)(-a_F)<e$，再次矛盾。$a_F=0$ 也直接不满足 $a_F-q b_F>0$。因此 $a_F>0$，而 $b_F\ge a_F$ 迫使 $q<1$。结论得证。

## 建立可计算的几何坐标

取六个无量纲参数 $a,b,P,D,R,k$。由式 (1)、(2)、(5) 可有理恢复

$$
\begin{aligned}
a_F&=a+(a-1)/(D_1 n_F),&
e&=(a_F-1)(a-1)/P,\\
b_F&=b a_F/a+(b-a)(a_F-e)/(aD_1),&
A_C&=K b-\kappa R b_F-\Lambda D,\\
A_F&=A_C/R,&u&=qW/(a_F-q b_F-e),\\
t_1F_C&=P/u,&gF_C&=(b-a)/u.
\end{aligned}
$$

在 $F_C=1$ 的长度单位下顺次恢复四个曲率。最后单独追迹 d 线，将所有长度和半径按同一倍率放大，使该线焦距落在目标处。等式使用两色的真实折射率，不要求系统恰好具有相同的两色焦距。实际光斑优化时允许传感器单独移动。

[反解程序](far_exact.py)从评分器反读的二进制浮点数构造精确分数。对[50 个参考处方](runs/far_exact_check.json)，每一个原始曲率、距离及两色等式都精确恢复。双精度另测了 5,541 个远端初值，前六个搜索变量的最大绝对往返误差为 $4.24\times10^{-12}$ 以下。

在所证域内，给定 $a$ 后有 $P\le a[1+(n_C-1)/s]-n_C$，并有 $a_F\le b_F<a_F/q$。利用 $e=(a_F-1)(a-1)/P<a_F-q b_F$，可直接对 $b_F$ 和 $e$ 设有限采样区间，再恢复 $P,b$。实施见[有界坐标生成](far_box.py)和[随机往返核验](runs/far_box_check.json)。$a=1$ 时 $e=0$，要改回 $P$ 作坐标。抽样不宣称穷尽这个退化面，也没有把上面的透射条件当成充分可行性证书。

## 气隙、厚度与弱光焦度的界

以下仍以已证的正常分支为前提。写 $B_0=K b-\kappa R b_F=A_C+\Lambda D$，这是无量纲高度，和带单位的 $B_C$ 不同。由式 (1) 直接展开得

$$
\begin{aligned}
W &= W_0+W_1/D,\\
W_0&=\Lambda[b_F+\kappa(Rb_F-b)/R],\qquad
W_1=\kappa K(Rb_F-b)^2/R\ge0,\\
W &= \Lambda b b_F/B_0 + W_1 A_C/(D B_0).
\end{aligned} \tag{8}
$$

所以固定 $a,b,P,R,k$ 后，前片无量纲光焦度幅值 $u=u_0+u_1/D$，其中 $u_j=qW_j/(a_F-q b_F-e)$。它随无量纲后片厚度单调不增。$W_1=0$ 的退化情形应单独处理。

### 不需要镜筒总长的气隙界

令 $\eta=b/a$。式 (5) 推出 $1\le\eta\le b_F/a_F<1/q$。只要气隙为正，中间的不等号就是严格的。将式 (8) 最后一项的非负性用于 $gF_C=(b-a)/u$，得到

$$
gF_C\le \frac{B_0}{\Lambda}
\left(1-\frac1\eta\right)\left(\frac{a_F}{q b_F}-1\right)
\le \frac{B_0}{\Lambda}
\left(1-\frac1\eta\right)\left(\frac1{q\eta}-1\right).
$$

最右的乘积是关于 $1/\eta$ 的凹二次式，最大值在 $1/\eta=(1+q)/2$ 取得。故

$$
\boxed{\displaystyle g<\frac{(1-q)^2}{4q}
\left(t_2+\frac{B_C}{\Lambda}\right)} . \tag{9}
$$

再令 $H=1+\kappa(1-R)$，$h=R m_F/(q n_F)$。因为 $b_F/b\ge a_F/a$，有

$$
B_0\le\eta\,[h+a(H-h)] .
$$

若只用主光线界，可取 $a_{\max}=25$。如果 $H\le R m_F$ 且 $h>H$，可将上界进一步收紧到 $\min(25,\max(1,(h-A_C)/(h-H)))$。证明如下。$a\ge1$ 时 $a_F\ge a$。式 (5) 给出 $a_F-e>q b_F$，故

$$
B_0 \le b[H-h(1-1/a)]-R m_F(b-a)
\le a H-h(a-1).
$$

第一步利用 $b_F=b a_F/a+(b-a)(a_F-e)/(aD_1)$ 展开，第二步使用 $b\ge a$。由 $A_C<B_0$ 即得。若 $a<1$ 已自动满足这个上界。

设 $M_*=\max(h,h+a_{\max}(H-h))$。对 $(\eta-1)(1/(q\eta)-1)$ 在允许区间求最大值，可消去后片厚度变量

$$
gF_C\le\frac{M_*}{\Lambda}(1/\sqrt{q}-1)^2,\qquad
t_2F_C\le(M_*/q-A_C)/\Lambda. \tag{10}
$$

### 固定两色基点的前片光焦度下界

任选 $0<z\le1$，记 $M=\max(h,H)$。当 $a\le z$，有 $a_F\le a$、$B_0\le M/q$。将其代入式 (3) 最后一行，给出下式第一项。当 $a\ge z$，有 $B_0/b\le H+h(1/z-1)$。将其代入式 (8) 最后一行，得到第二项。两者都用了 $a_F-qb_F-e\le(1-q)a_F$。合并得到

$$
u\ge\frac{q\Lambda}{1-q}
\min\left[
\frac{A_F}{z}\left(1-\frac{M}{4\kappa K q A_C}\right),
\frac{1}{H+h(1/z-1)}
\right].
$$

若第二个分母非正，$a\ge z$ 的支路为空，只需保留第一项。取 0 和所有有效下界中的最大值 $u_*$，再由式 (4) 得到

$$
|p_C|\ge F_C u_*,\qquad
t_1\le \frac{a_{\max}[1+(n_C-1)/s]-n_C}{F_C u_*}
\quad (u_*>0).
$$

[数值核验](runs/far_exact_check.json)使用分数运算，按 $z=j/100$ 逐个比较一百个有理数下界，平方根采用整数平方根向下包围。下表使用 r2edge 的玻璃和两色基点 $A_F,A_C,F_F,F_C$。独立变化这些量时，必须重新计算相应的界。

| 量 | 实际值 | 保守界 |
|---|---:|---:|
| C 线首片光焦度绝对值，mm⁻¹ | 0.01878063 | ≥ 0.01306818 |
| 气隙，后片厚度固定，mm | 0.96823 | < 6.83617 |
| 气隙，厚度均可变，mm | 0.96823 | ≤ 11.81314 |
| 后片厚度，mm | 41.38092 | ≤ 184.32642 |
| 前片厚度，mm | 134.00638 | ≤ 1,357.298 |

这些不等式排除了保持上述两色数据时，把第一片调成接近无焦或把镜筒无限延长的做法。它们未给出真实光斑损失的全局下界。

## 覆盖连续两色基点邻域的严格界

封闭形式的界还可以收紧。这里分开考虑两个范围。第一个固定 r2edge 的两色基点，第二个只固定玻璃为 SCHOTT N-KZFS11 和 SUMITA K-GFK68，并允许下列区间内的系统基点同时变化

$$
100\le 1/F_C\le102\ {\rm mm},\qquad
70\le B_C\le78\ {\rm mm},\qquad
0.9998\le A_C/A_F\le 1.0002 .
$$

保留本节之前的物理假设，包括 F、C 近轴后焦差至多 0.1 mm。较宽的第二个范围是为了检验对基点微调的敏感性，不是比赛额外约束。$A_F>0$ 和 $F_F>0$ 由上述区间及 $B_F\ge69.9$ 自动满足。

[有理包围程序](far_region.py)以 128×80 个闭矩形覆盖完整的 $a,\eta$ 区间，不用采样值代表整个矩形。[逐项证书](runs/far_region.json)给出分数形式的界和最宽的单元。输出中也有对 far_equal、r3focus 两个具体基点的单独检查。以下十进制读数均向保守方向取舍。

| 物理量 | 固定 r2edge 基点 | 允许上述邻域 |
|---|---:|---:|
| 首片 C 线光焦度幅值，mm⁻¹ | ≥0.0142239 | ≥0.0113453 |
| 首片 d 线光焦度幅值，mm⁻¹ | ≥0.0142773 | ≥0.0113908 |
| 气隙，mm | ≤6.260 | ≤8.260 |
| 后片厚，mm | ≤76.999 | ≤90.817 |
| 首片厚，只用主光线，mm | ≤754.687 | ≤1,002.992 |
| 首片厚，加上边缘通光，mm | ≤583.916 | ≤823.929 |
| 两片厚度与气隙之和，加上边缘通光，mm | ≤615.165 | ≤862.936 |

最后一行不含到传感器的后焦距离。这些界解释了为什么保留该玻璃和邻近基点时，24 mm 气隙与 d 线弱于 0.008 mm⁻¹ 的前片都不可行。换到其他材料或大幅改变基点后，需要重新计算这些界。

### 矩形上的必要条件

令 $\delta=1/(D_1 n_F)$，$y=e/a_F$，$\xi=b_F/a_F$ 和 $v=1-y-q\xi>0$。由式 (5) 和 (8)

$$
\begin{aligned}
\xi&=\eta+(\eta-1)(1-y)/D_1,\\
\xi&\ge\eta/[1-q(\eta-1)/D_1],\\
v&=\left[1-q(\eta-1)/D_1\right]\,(1-y)-q\eta,\\
B_0&=\eta[h+a(H-h)]-R m_F(\eta-1)a_F(1-y)/q\\
&\le\eta[h+a(H-h)]-R m_F(\eta-1)a_F\xi .
\end{aligned}
$$

式 (4) 和 $a>0$ 推出 $a>0.09$。由上节的上界取 $a\in[0.09,a_{\max}],\,\eta\in[1,1/q]$。对变化的基点，写 $H_+,h_-,h_+$ 为相应区间的端点。这里 $H_+\le R_-m_F$ 且 $H_+<h_-$。当 $a\ge1$，以 $H_+,h_-$ 代入上节的 $a_{\max}$ 公式，并在分子使用 $A_C$ 的下界。对 $a<1$，$h+a(H-h)$ 在 $h_+$ 取上界。另有 $\Lambda\ge1-0.1D_2/69.9$。

在每个闭矩形上，用端点逐项给出 $P_+,a_{F,+},v_+$ 和 $L\ge B_0-A_C=\Lambda D$。例如

$$
P_+=a_+[1+(n_C-1)/0.052]-n_C,\qquad
y\ge\frac{(1+\delta)\operatorname{dist}(1,[a_-,a_+])^2}{P_+ a_{F,+}} .
$$

排除只有非正上界的单元。令 $b_\pm=a_\pm\eta_\pm$，$A_\pm$ 为 $A_C$ 区间端点，$\Delta_b$ 为区间 $[b_-,b_+]$ 与 $[A_-,A_+]$ 的距离。由式 (3) 的第二行和第三行同时取界

$$
u\ge U=\frac{q\Lambda_-}{R_+ a_{F,+}v_+}
\max\left(A_{-}-\frac{L}{4\kappa K},
  A_{-}+\frac{A_{-}-b_+}{\kappa}+\frac{K\Delta_b^2}{\kappa L}\right).
$$

本次所有保留单元中 $U>0$。这给出 $gF_C\le(\eta_+-1)a_+/U$，$t_1F_C\le P_+/U$。后片还满足 $D<m_C(b+A_C/u)$。若相反，则后片孤立光焦度的恒等式 $w_C b/F_C=1+u(b-D/m_C)/A_C$ 要求 $w_C\le0$。由曲率反解可知 $m_C(b-A_C)/D<1$ 且 $m_C(b-A_C)/D+u>0$，故 $c_2>0,c_3<0$。此时 $w/(m-1)$ 随折射率增大而减小，与 $w_d>0$ 矛盾。因此程序在 $L/\Lambda_-$ 和 $m_C(b_++A_+/U)$ 中取较小的上界。

由 d 线和 C 线的式 (2)，令 $\ell=(n_d-n_C)/(n_C-1)$ 和 $e_d=(a_d-1)(a-1)/P$，可直接得到

$$
\frac{p_d}{p_C}=\frac{a_d+\ell(a_d-e_d)}a,\qquad
\frac{a_d}{a}=1+\frac{\ell}{n_d}(1-1/a),\qquad
0\le e_d\le e\le(1-q)(1+\delta)a .
$$

这使 $|p_C|$ 的下界可以转为比赛所用的 $|p_d|$ 下界。全部运算使用有理数，程序部分中间量按 $10^{-12}$ 的步长向外取整以限制分母长度。换算成毫米时使用 $F_C$ 的下界。

### 用一条真实边缘光线限制首片厚度

这里额外要求 3° 的 C 线正子午边缘光线在光阑上高度 $Y\ge6.2499$ mm 并实际通过第一片。锁定程序的边缘采样归一化半径是 $1-10^{-6}$。以下推导针对精确的子午光线，不将求交容差视作增加通光的手段。

设 $n=n_C,\ \theta=3^\circ,\ w=\cos\theta$，$I$ 为第一界面的带符号入射正弦。与主光线相比有 $I-s=c_0Y f$。光阑为顶点平面时 $f=w$，球面光阑时 $f=w-s c_0Y/(1+\sqrt{1-(c_0Y)^2})$，故两者都有 $f>0.945$。第一片内折射方向的约化正弦为

$$
V(I)=n\sin(\theta-\alpha),\qquad
\alpha=\arcsin I-\arcsin(I/n).
$$

因 $|\tan\alpha|\le\sqrt{n^2-1}<2$、$\cos\alpha\ge\sqrt{1-I^2}$，可得

$$
-V'(I)=n\cos(\theta-\alpha)
\left(\frac1{\sqrt{1-I^2}}-\frac1{\sqrt{n^2-I^2}}\right)
\ge0.89(n-1)=J .
$$

写 $\tau=t_1 c_0=n(1-a)/(n-1)$、$z=t_1 c_1=[P+n(1-a)]/[a(n-1)]$。由直线相对两球心的垂距，第二面的带符号出射正弦为 $(1+z)V+(c_1/c_0)(I-V)$。利用 $V(s)=s$ 及中值定理得到

$$
S_2=(1+z)s+\frac{Y f}{t_1}\{z+J_*[z(1-\tau)-\tau]\},\qquad J_*\ge J .
$$

首面为平面时取连续极限。若矩形内 $\tau\le\tau_+<1$ 且 $z\ge\max(0,\tau_+/(1-\tau_+))$，方括号非负。用 $S_2\le1$，$s_0=0.052$ 和 $C=0.945\,(6.2499)\,U F_{C,-}/P_+$ 得

$$
z\le\frac{1-s_0+C J\tau_+}{s_0+C[1+J(1-\tau_+)]}.
$$

将右式与上述 $z$ 的两个门槛取最大，可同时覆盖未达到门槛的分支。由 $P=a(n-1)z-n(1-a)$ 更新 $P_+$，重复三次。对 $\tau_+\ge1$ 的矩形保留原有主光线上界。这里没有把边缘光束条件外推到其他光阑位置。

[边缘光线复核](far_edges.py)分别以矢量 Snell 定律直接求交、代入上式计算第二面的出射正弦。对 18 个前置平面光阑和 5 个首面球面光阑处方，[两者的最大绝对差](runs/far_edges.json)为 $3.34\times10^{-16}$ 以下。far_equal 的该值由主光线的 0.38734 升至正边缘的 0.72229，可见单用主光线会高估玻璃内部能容纳的角度余量。

## 非局部起点的生成

除了直接抽取六个坐标，还按首片光焦度、首片厚度、气隙及后片光焦度分层。给定 $u$ 时可由 $D=u_1/(u-u_0)$ 恢复后片。若给定的是后片孤立光焦度与系统光焦度之比 $\omega=w_C/F_C$，则由后片传递矩阵

$$
\omega b=1+u(b-D/m_C)/A_C.
$$

代入 $A_C=B_0-\Lambda D$ 后，在 $D>0$ 的域中，方程至多为二次

$$
\left[(\omega b-1)\Lambda-u_0/m_C\right]D^2
+\left[u_0 b-u_1/m_C-(\omega b-1)B_0\right]D+u_1 b=0.
$$

[分层程序](far_level.py)测试两根并保留首个符合几何预筛的正根。[独立回代](runs/far_levels_check.json)对 7 类各 65,536 个起点测试，其中 6 类有通过预筛的样本。两根中较近根的最大归一化回代误差约 $6.95\times10^{-12}$。第 16 类没有可保留的起点，该空集不能证明物理不可行。

## 计算结果

### 搜索分配

最初的 [X、Y 两批](far_chart.py)使用两色条件的一阶近似。取 $R=k=1$，将两片玻璃的色散按同一小参数缩放到零，固定 $q$ 与 $a,b,P,D$。此时 $n,m$ 是极限折射率，$D_1,D_2$ 同阶趋于无穷大。式 (1)、(8) 中 $\kappa(b_F-b)$ 与 $\kappa K(b_F-b)^2$ 的极限分别是 $L$ 和 $L^2$。于是

$$
L=\frac{m}{q a}
\left[\frac{b(a-1)}{n}+(b-a)\left(a-\frac{(a-1)^2}{P}\right)\right],\qquad
A=b-L-D,\qquad
u=\frac{q(b+L+L^2/D)}{a-q b-(a-1)^2/P}.
$$

程序在这一步用 d 线折射率及通常的阿贝数之比。X 和 Y 各按四种坐标分布，分别遍历 1,125,750 个按阿贝数由小到大排列的玻璃对。实际追迹始终使用冻结库内的三色折射率。前端球面光阑与顶点平面光阑都参加了搜索。

[Z 批](far_anchor.py)使用精确的两色映射，尝试把已有结构迁移到不同玻璃上。八个起点中四个使用了 r2edge，这一批不能算作独立复现。[grid 和 focus](far_grid.py)分别对完整目录与选择性目录做无原处方初值的搜索。[slice](far_level.py)使用上节的功率与长度反解。后三批对每个材料组合采用独立随机平移的格点，六个方向步长为前六个素数的平方根，坐标按模一折回。部分材料子集优先考虑异常部分色散和较小的两片相对部分色散差。这些筛选受前期成果启发，属于有先验的搜索。

初筛利用像面移动时质心化横向误差的线性关系。设当前残差为 $r$，沿像面位移的导数为 $v$，则固定形状的最优位移在规定区间内为 $-r^\top v/(v^\top v)$ 的投影。[GPU 追迹](far_gpu.py)在稀疏光瞳上计算这一投影，保留综合结果及各结构组的优先候选。[分组拟合](far_fit.py)只在内存中给内部优化器附加临时的结构惩罚。之后移除该项，为候选重新求解完整光束问题。各批次的粗筛阈值、样本数及前置迭代不同，表中数字用于说明覆盖范围，不能直接比较算法效率。

| 批次 | 构造次数 | 几何预筛通过 | 粗追迹阈值内 | 分组精修起点 | 后续保留 | 最低本地估计 RMS，µm |
|---|---:|---:|---:|---:|---:|---:|
| far_X | 4,503,000 | 476,232 | 161,192 | 2,272 | 235 | 1.428982017 |
| far_Y | 4,503,000 | 948,016 | 443,766 | 3,269 | 259 | 1.413858641 |
| far_Z | 9,006,000 | 4,779,452 | 1,416,646 | 6,639 | 226 | 1.311575206 |
| far_grid | 5,761,291 | 648,160 | 179,122 | 3,815 | 261 | 1.369406775 |
| far_focus | 9,213,536 | 3,856,031 | 1,481,305 | 5,574 | 227 | 1.311575206 |
| far_slice | 8,788,518 | 617,821 | 254,864 | 1,917 | 241 | 1.311575206 |
| 合计 | 41,775,345 | 11,325,712 | 3,936,895 | 23,486 | 1,449 | |

[汇总数据](runs/far_search.csv)按实际生成次数计。重复使用的材料、参考结构和不同坐标下相近的点都在内。不能把这些次数当作独立的可行处方数。粗追迹中 slice 曾给出约 1.2513 的低估值，见[过程日志](runs/far_slice.log)。增加光瞳节点并执行完整约束后，这项表面优势消失。

### 无原处方初值的复现

从 [focus 直接精修 19 种候选](runs/far_refocus.log)和 [slice 直接精修 30 种候选](runs/far_stune.log)，以玻璃组合及光阑位置去重。两次都选到 SCHOTT N-KZFS11 在前、SUMITA K-GFK68 在后、顶点平面光阑。焦距先留出 0.00001 mm 的上限余量，随后在 [相同的 100.99999998 mm 焦距](far_repeat.py)下做最后三档约束优化。两次均使用精确的 12.5 mm 入瞳直径。锁定的本地 v2.1.0 评测给出下表，分数越低越好。

| 文件 | 官方算法分数 | 用途 |
|---|---:|---|
| [far_recovered](models/far_recovered.report.json) | 0.004300573501495981 | focus，保留 0.00001 mm 焦距余量 |
| [far_equal](models/far_equal.report.json) | 0.00430057289418309 | focus，参考焦距 |
| [far_equal_slice](models/far_equal_slice.report.json) | 0.004300572894189652 | slice，参考焦距 |
| [r2edge](models/r2edge.report.json) | 0.004300572894198921 | 原参考 |
| [r3focus](models/r3focus.report.json) | 0.0043005728929725135 | 主线进一步微调后的对照 |

两条不同初值路线与 r2edge 分别相差 $1.58\times10^{-14}$ 和 $9.27\times10^{-15}$，量级与不同浮点程序间的误差相近。最低分仍比 r3focus 高约 $1.21\times10^{-12}$。**本次独立复现没有取得实质性的成像改进。**

[far_equal 可提交格式文件](models/far_equal.optiland.json)在[单独的官方 CLI 复评](runs/far_cli.log)中也合格。轴向 F、C 焦差 0.0139703 mm，0°、1.5°、3° 的多色 RMS 分别为 0.985272、1.029199、1.769372 µm，汇总为 1.311575 µm。其[额外 25 场复核](runs/far_equal_fields.csv)在 3° 取得最大 RMS。光圈、焦距及轴向色差均从官方程序重新提取的系统核验。该文件只是数值最优化结果，焦距距上限约 20 皮米，无制造容差保证。

### 保留结构约束的结果

为避免各支路都被局部寻优带回同一结构，另用 [SLSQP 硬约束](far_hard.py)单独比较各结构，固定 d 线焦距为 100.99995 mm。第一轮每组最多尝试四个不同材料对，第二轮一般以十六对为预算，超厚结构额外精修。下表只列[通过官方资格检查的结果](runs/far_locked.csv)。三段长度依次为首片厚、气隙和后片厚，单位均为 mm。每行是一次搜索所找到的数值上界，并非该组的最优性证明。

| 条件 | 文件 | 三段长度 | RMS，µm | 分数 |
|---|---|---:|---:|---:|
| 不保留组别约束 | [far_hold_0](models/far_hold_0.report.json) | 134.006 / 0.968 / 41.381 | 1.311576 | 0.004300576 |
| 首片 ≥151 | [far_hold_1](models/far_hold_1.report.json) | 151.000 / 1.035 / 40.795 | 1.403568 | 0.004925006 |
| 首片 ≥246 | [far_hold_2](models/far_hold_2.report.json) | 246.000 / 1.121 / 44.140 | 2.193375 | 0.012027232 |
| 首片 ≥480 | [far_long_3](models/far_long_3.report.json) | 480.001 / 4.540 / 11.474 | 13.261433 | 0.439664007 |
| 气隙 ≥8 | [far_hold_4](models/far_hold_4.report.json) | 104.325 / 8.000 / 35.830 | 2.256734 | 0.012732125 |
| 气隙 ≥24 | [far_hold_5](models/far_hold_5.report.json) | 20.457 / 24.000 / 16.417 | 5.736217 | 0.082260470 |
| 后片 ≥78 | [far_hold_7](models/far_hold_7.report.json) | 91.769 / 0.381 / 78.392 | 1.741267 | 0.007580025 |
| 两片均为弯月 | [far_hold_8](models/far_hold_8.report.json) | 11.631 / 0.000025 / 38.838 | 5.404529 | 0.073022325 |
| 首片 d 线光焦度幅值 ≤0.008 mm⁻¹ | [far_hold_9](models/far_hold_9.report.json) | 52.942 / 0.159 / 75.341 | 1.769619 | 0.007828880 |

后片孤立光焦度不高于 0.0075 mm⁻¹ 以及首片出射接近临界角两组在本批预算下没有得到满足约束的解。气隙至少 48 mm 和首片在 d 线大幅扩束两组在分组筛选后没有保留起点。各组按程序顺序赋值，组别可被后续条件覆盖。缺失一组不能排除相应的物理解。[全组记录](runs/far_hold_profiles.json)包含各轮不合格的本地候选。双弯月组的轴向气隙仅约 25 nm，不建议按该数字装配。

超厚结构出现过两次不同的失败。最早的 [far_hold_3](models/far_hold_3.json) 首面曲率约为 $-9.84\times10^{-9}$ mm⁻¹，平面前光阑要求正曲率，[导出断言](runs/far_heldofficial.log)拒绝该设计。加强曲率方向约束后，[far_boundary_3 的官方失败报告](runs/far_boundary_3_failed.json)仍显示畸变达到 0.700369%，超出 0.5%。两者都未计入合格结果。随后在求解中加入 48 个每隔 0.0625° 的 d 线畸变不等式，目标阈值 0.4991%。最终 [far_long_3](models/far_long_3.optiland.json) 的总长为 598.922 mm。其 [25 场数据](runs/far_long_3_fields.csv)和更密的 3,000 个非零视场检查显示，0.001° 处绝对畸变约 0.499702%，仅余约 0.000298 个百分点。采样结果不能取代连续区间证明。

### 交叉核验

[汇总程序](far_summary.py)从本支路生成的 16 份合格报告反读光学系统，调用独立的 [Cartesian 球面求交与矢量 Snell 折射](audit.py)，用 16×64 和 48×192 两档光瞳积分重算三场分数，并附加 1,440 条零积分权重的边缘光线。另用 24×96 积分在 0° 到 3° 间以 0.125° 的间隔检查全光束的传播方向、径向余量、全反射及光阑定位。所有系统还按 0.001° 间隔扫描主光线相对畸变。密积分与锁定分数的最大绝对差为 $1.66\times10^{-13}$，far_equal 的差为 $5.69\times10^{-15}$。前端平面光阑与球面在中心点的传播距离为零，零权重边缘线在光阑上径向余量也为零。脚本对这两项分别允许 $10^{-8}$ 和 $10^{-7}$ mm 的几何舍入误差。

[核验汇总](runs/far_summary.json)包含有限色反解的精确分数检查。[结果总表](runs/far_locked.csv)含文件摘要、材料、各项几何量及复核误差。16 个文件中有不同阶段重复获得的结构，不能理解为 16 个独立的极小点。这里的官方分均为本地运行锁定程序得到，未向网站提交。


## 复现步骤

从本目录的副本开始。环境、冻结玻璃、数值库和本地追迹器编译方法见[原始说明](REPRODUCE.md)与[第二轮说明](R2_RUN.md)。保留 `runs/r2_qualify.json`、`models/r2edge.json`、`models/r2edge.report.json` 和目录数据。以 `E` 指向 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 根目录，`P` 指向锁定的评测 Python，`G` 指向安装 CuPy 与 CUDA 环境的 Python。实际测试用 RTX PRO 4500 Blackwell、FP64、单 CPU 核 22，nice 增量 15。搜索使用共享 GPU 锁和 0.22 占空比。占空比是主动执行与休息的时间分配，不能直接等同于设备瞬时利用率。正式评测按照规则在 CPU NumPy 上运行。

在 11 个 GPU 批次的原始保护日志中，各批从取得锁到末次采样的秒数之和为 168.47 秒。373 个整机采样点的 GPU 利用率算术平均为 22.52%，瞬时最高 100%，GPU 温度最高 49 °C，GPU 功率最高 69.34 W，CPU 温度最高 78 °C。以上只统计 chartA、chartB、fitX、fitY、Z、fitZ、grid、focal、fitF、slice、fitS 的 runs/far_*.csv 记录，不含排队、CPU 证明与复核时间。整机采样含同期其他程序的负载，不能据此估算本算法独占能耗。

以下使用 Bash。保护程序需要本地温度传感器和 NVML。只查分可单独运行第一组命令，无需 CuPy 和编译本地优化器。完整搜索按批次保存随机种子、候选数组和分数。调度及浮点实现的差异可能影响排序末位。

```bash
export PYTHONPATH="$E:${PYTHONPATH:-}"
export RMS_CORE=22 RMS_DUTY=.22 NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
run_far_cpu() { DEVICE_RMS=cpu "$P" guard.py "$@"; }
run_far_gpu() { DEVICE_RMS=gpu RMS_TIMEOUT=111 "$G" guard.py "$@"; }
sha256sum models/far_equal.optiland.json
run_far_cpu far_cli "$E/challenge_evaluator.py" --challenge doublet models/far_equal.optiland.json >runs/far_cli.log
```

本次 far_equal 输入的 SHA-256 为 `a1ebb5dbe815cd3f15aeab1ea9b341323518eb483635a13bc7a2d067df7176dd`。初值生成、精确反解和迁移实验如下。反解程序读取执行当时目录中所有合格的报告，所以在包含后续设计的目录里重新运行时，参考文件数会超过原来记录的 50 份，前端负片组也可能超过 27 份。

```bash
run_far_cpu far_chart far_chart.py 32768
run_far_gpu far_chartA far_gpu.py far_X 118719 384 0 1 2 3
run_far_gpu far_chartB far_gpu.py far_Y 897072 650 4 5 6 7
run_far_gpu far_fitX far_fit.py far_X far_Xfit
run_far_gpu far_fitY far_fit.py far_Y far_Yfit
run_far_cpu far_enclosure -c 'from far_exclude import *;check();examine()'
run_far_gpu far_Z far_anchor.py far_Z 860 r2edge,0 r2edge,1 r2edge,2 r2edge,3 far_Yfit:1,1 far_Xfit:2,1 far_Yfit:4,1 far_Yfit:8,0
run_far_gpu far_fitZ far_fit.py far_Z far_Zfit
run_far_cpu far_ztune r2_tune.py far_Zfit far_Ztune 22
```

无原处方初值的格点与参数分层实验可独立于 X、Y、Z 运行。原实验将 grid 的精修与 slice 的起点生成合并在一次 GPU 锁内。下列命令拆成两次，各自使用相同种子和参数。

```bash
run_far_cpu far_box far_box.py 32768
run_far_cpu far_levels far_level.py check 65536
run_far_gpu far_grid far_grid.py far_grid 15159 740 0,1125750 2,1125750 3,1125750 4,1125750 7,1258291
run_far_gpu far_focal far_grid.py far_focus 457903 1832 1,2719440 5,4220416 6,2273680
run_far_gpu far_fitF far_fit.py far_focus far_Ffit
run_far_cpu far_refocus r2_tune.py far_focus far_recovered 19
run_far_gpu far_gridfit far_fit.py far_grid far_gridfit
run_far_gpu far_slice far_level.py far_slice 49704 658 10,1125750 11,1125750 12,1034860 13,1125750 14,2266200 15,2110208
run_far_gpu far_fitS far_fit.py far_slice far_Sfit
run_far_cpu far_stune r2_tune.py far_slice far_Stune 30
run_far_cpu far_repeat far_repeat.py
```

硬约束、原生文件导出与交叉核验如下。两次 `FAR_STRICT=0` 只用于复现早期探索时的阈值。程序默认加强首面曲率的方向限制。未通过导出检查的 far_hold_3 不会送交官方评分，超厚结构只使用后续独立求解的 far_long_3。

```bash
FAR_STRICT=0 run_far_cpu far_hard far_hard.py far_family 4 far_Xfit far_Yfit far_Zfit
run_far_cpu far_independent far_independent.py far_cartesian far_Ztune far_Stune far_recovered far_family_{0,1,2,4,5,7,8,9}
run_far_cpu far_official verify.py far_recovered far_family_{2,5,8,9}
bank=(far_Xfit far_Yfit far_Zfit far_gridfit far_Ffit far_Sfit)
FAR_STRICT=0 run_far_cpu far_profiles far_hard.py far_hold 16 "${bank[@]}"
run_far_cpu far_heldofficial verify.py far_equal far_equal_slice far_hold_{0,1,2}
run_far_cpu far_heldofficial2 verify.py far_hold_{4,5,7,8,9}
FAR_GROUP=3 FAR_STRICT=1 FAR_DENSE=1 run_far_cpu far_long far_hard.py far_long 36 "${bank[@]}"
run_far_cpu far_longofficial verify.py far_long_3
run_far_cpu far_collect far_summary.py
run_far_cpu far_region4 far_region.py r2edge far_equal r3focus
run_far_cpu far_edges far_edges.py
```

若要单独复现畸变超标的中间设计，使用 `FAR_GROUP=3 FAR_STRICT=1 FAR_DENSE=0 run_far_cpu far_boundary far_hard.py far_boundary 32 "${bank[@]}"`，随后执行 `run_far_cpu far_boundaryofficial verify.py far_boundary_3`。该模型的[不合格输入](runs/far_boundary_3_unqualified.optiland.json)与[原始失败报告](runs/far_boundary_3_failed.json)单独保存在 runs 目录。汇总程序要求 models 目录下所有 far_ 开头的正式报告均合格，复现失败时应使用单独副本。

