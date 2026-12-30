# 用两片主面随波长的移动反解真实厚片

[实现与直接矩阵校验](d5gc_principal.py) · [固定 d 线整机矩阵的五次反解](D5GC.md) · [薄片判据及边界](D5GC_REVERSAL.md)

这里指定的六个量是前后两片独立 d 线功率、总 d 线 Petzval、系统在 F 与 C 的光焦度、系统的近轴 F−C 后焦距差。d 线整机焦距由单位长度固定。与五次反解相比，这组约束允许整机主面改变，直接针对真实双片的材料与结构补偿。正则条件下只需解一元至多三次方程。所有间距除以焦距 $f_d$，所有光焦度乘以 $f_d$。

## 1　单个厚片

设一片玻璃在 d 线的折射率为 $n$，前、后两面的光焦度为 $r,s$，中心厚度为 $n\tau$。以折射后的约化角为第二个坐标，折射矩阵和传播矩阵分别为
$$
 R(p)=\begin{pmatrix}1&0\\-p&1\end{pmatrix},
 \quad T(d)=\begin{pmatrix}1&d\\0&1\end{pmatrix}.
$$
记孤立功率 $p=r+s-\tau rs$ 和 Petzval 项 $\mathcal P=(r+s)/n$。若 $p\ne0$，
$$
 R(s)T(\tau)R(r)=T(b)R(p)T(a),\qquad
 a=\frac{\tau s}p,\quad b=\frac{\tau r}p.
$$
$a,b$ 允许有符号。它们用于分解光学矩阵，实际空气隙和玻璃厚度仍须满足物理要求。

在另一条光谱线上令折射率为 $N$，$D=(N-n)/(n-1)$，$v=n(1+D)/N$，并定义
$$
\sigma=1-\mathcal P/p,\qquad U=1+\sigma D.
$$
由两个表面的实际功率都乘 $1+D$、约化厚度乘 $n/N$ 得到
$$
 \frac{p_\lambda}{p}=vU,\qquad
 a_\lambda=\frac aU,\qquad b_\lambda=\frac bU.
$$

确实，$\tau rs=n\mathcal P-p$ 且 $v-1=D/N$，所以
$$
p_\lambda=(1+D)\left[p-(n\mathcal P-p)\frac D N\right]
 = p\frac{n(1+D)}N(1+\sigma D).
$$
两个主面移动公式再由约化厚度与表面功率相乘后除以 $p_\lambda$ 得到。公式精确包含三条实际折射率，不截断色散序列。

## 2　把两个波长的整机功率变成线性约束

第二片的相应量用下标 2 表示，其 d 线功率、折射率为 $q,m$。令实际空气隙为 $g$，两片主面的有符号间隔为 $H=g+b_1+a_2$。因 d 线总光焦度为一，
$$
 H=\frac{p+q-1}{pq}.
$$
$H$ 可以是负数，即使实际 $g$ 为正。这正是将普通薄片正气隙结论用于厚片时需要特别注意的差别。

给定总 Petzval $\mathcal P=\mathcal P_1+\mathcal P_2$ 后只剩一个形状变量
$$
 x=\sigma_1,\qquad y=\sigma_2=\frac{p+q-\mathcal P-px}{q}.
$$

设置 $A=y a_2,\ B=x b_1$。对 F、C 两色分别用 $d_\lambda,e_\lambda$ 记两片的 $D$ 值，$U_\lambda=1+x d_\lambda,\ W_\lambda=1+y e_\lambda$。把相应的 $v$ 记为 $v_{1\lambda},v_{2\lambda}$。两片的功率为 $p_\lambda=p v_{1\lambda}U_\lambda$ 与 $q_\lambda=q v_{2\lambda}W_\lambda$，间隔则是
$$
 H_\lambda=H-\frac{d_\lambda B}{U_\lambda}-\frac{e_\lambda A}{W_\lambda}.
$$

指定整机功率 $\Phi_\lambda=p_\lambda+q_\lambda-H_\lambda p_\lambda q_\lambda$ 等价于
$$
 C_\lambda B + E_\lambda A=R_\lambda,\quad
 C_\lambda=d_\lambda W_\lambda,\quad E_\lambda=e_\lambda U_\lambda,
$$
$$
 R_\lambda=\frac{\Phi_\lambda}{p q v_{1\lambda}v_{2\lambda}}
 -\frac{U_\lambda}{q v_{2\lambda}}-\frac{W_\lambda}{p v_{1\lambda}}+H U_\lambda W_\lambda .
$$

左侧系数为 $x$ 的仿射函数，右侧至多二次。定义
$$
 \Delta=C_F E_C-C_C E_F,\quad
 A_n=C_F R_C-C_C R_F,\quad
 B_n=R_F E_C-R_C E_F.
$$
只要 $\Delta\ne0$，$A=A_n/\Delta,\ B=B_n/\Delta$。由于 $C_\lambda,E_\lambda$ 的最高次项成比例，$\Delta$ 的二次项相消。$R_\lambda$ 的二次项也有相同的 $d_\lambda e_\lambda$ 光谱因子，使两个分子至多二次。分子分母都能在有理数上直接验证。

## 3　近轴后焦差实际只需三次

令 $t=m(1-y)-1$。后片满足
$$
 a_2+b_2=(1+t)\tau_2,\qquad q a_2b_2=t\tau_2,
$$
从而
$$
 b_2=\frac{t A_n}{T},\qquad T=q(1+t)A_n-t y\Delta .
$$

整机从首顶点到末顶点的矩阵左上角为 $1-H_\lambda p_\lambda-\Phi_\lambda b_2/W_\lambda$。除以 $\Phi_\lambda$ 得到后焦距
$$
 Z_\lambda=\frac{L_\lambda-b_2}{W_\lambda},\qquad
 L_\lambda=\frac{1-pv_{1\lambda}U_\lambda/\Phi_\lambda}{q v_{2\lambda}} .
$$
$L_\lambda$ 仿射，$T$ 至多三次，看起来 $L_\lambda T-t A_n$ 可能有四次项。但它**一定被 $W_\lambda$ 整除**。

证明时取 $W_\lambda=0$，即 $y=-1/e_\lambda$。第二节线性方程给出
$$
 \Phi_\lambda\Delta=p_\lambda(\Delta+q v_{2\lambda} e_\lambda A_n).
$$
此点上 $1+t=t v_{2\lambda}$，所以 $T=t(\Delta+qv_{2\lambda}e_\lambda A_n)/e_\lambda$。若 $p_\lambda\ne0$，代回 $L_\lambda$ 就有 $L_\lambda T=t A_n$。作为系数的多项式恒等式，该相消也可由参数连续性推广到同时零点。计算时对 $W_\lambda$ 作一次多项式除法，单独保存余数检查。
 
因此令
$$
 Z_\lambda^*=\frac{L_\lambda T-t A_n}{W_\lambda}.
$$
两色的 $Z_\lambda^*$ 都至多三次，且 $Z_\lambda=Z_\lambda^*/T$ 共用一个分母。给定轴向近轴焦差 $\delta$，所需方程只有
$$
 Z_F^* - Z_C^*-\delta T=0 .
$$

## 4　物理回代与边界

对普通实根回代 $a_2=A_n/(y\Delta)$、$b_1=B_n/(x\Delta)$。设一片的已知主面偏移为 $h$、孤立功率为 $p$，$t=n(1-\sigma)-1$，则另一偏移为 $t h/(p(1+t)h-t)$。两侧偏移得到后
$$
 \tau=a+b-pab,\qquad r=pb/\tau,\qquad s=pa/\tau .
$$
两表面曲率分别为 $r/(n-1)$ 和 $s/(1-n)$。物理空气隙由 $g=H-b_1-a_2$ 求得。必须用未化简的逐面矩阵复算全部六个输入，并另查真实射线、镜片边缘和实际共同像面。

本参数化只生成正则解。若功率为零、$x$ 或 $y$ 为零、$\Delta$ 退化、主面回代分母为零或谱线功率为零，需要另行求解。非零三次首项保证至少一个实代数根，不能保证有物理根。数值实现也有根区间和病态筛选。因而没有以未找到合格根为依据排除任何材料组合。


## 5　正则根直接给出的曲率和厚度

还可以绕开主面偏移相减时的消差。依次令
$$
 t_1=n(1-x)-1,\quad t_2=m(1-y)-1,\qquad
 T_1=p(1+t_1)B_n-t_1x\Delta,\quad T_2=q(1+t_2)A_n-t_2y\Delta .
$$
令 $G_n=Hxy\Delta-y B_n-x A_n$。代入第二节表达式可见 $G_n$ 的三次项相消，因此它只到二次。直接使用
$$
 g=\frac{G_n}{xy\Delta},\qquad
 \tau_1=\frac{p B_n^2}{x\Delta T_1},\qquad
 \tau_2=\frac{q A_n^2}{y\Delta T_2},
$$
$$
 r_1=\frac{T_1}{B_n},\quad s_1=\frac{t_1 x\Delta}{B_n},\qquad
 r_2=\frac{t_2 y\Delta}{A_n},\quad s_2=\frac{T_2}{A_n}.
$$

[原始锚点的代数核查](d5gc_cubiccert.py)使用输入处方和三线折射率的十进制有理数。已知原处方恰好给出一个根，将其从三次方程中除去。余下二次式的判别式先给出候选数量。对于任何需要在二次根处判号的多项式，把它对二次式取余得到 $u+vx$。代入求根式后，判号只需比较两个有理数的符号与平方。这里检查分母非零、气隙非负、两片中心厚度、第一面符号及前片覆盖半径 6.25 mm 的必要条件。显示用的浮点根不参与判号。通过这些条件仍须独立实追。


## 6　指定两个色焦移后可再降为二次

[第二种反解](d5gc_quadratic.py)固定两片孤立功率 $p,q$、两个系统功率 $\Phi_F,\Phi_C$ 以及**两个**相对于 d 线的轴向近轴焦移 $\delta_F,\delta_C$。Petzval 总和可以变化。这给出了六个独立坐标的另一种选择。三色共焦所要求的信息比单纯 F、C 两端匹配更完整。

具体而言，$L_d=(1-p)/q$，$Z_d=L_d-b_2$。由 $Z_\lambda-Z_d=\delta_\lambda$ 和第三节的后焦距公式，
$$
 K_\lambda(x)=\frac{L_\lambda-L_d-\delta_\lambda}{e_\lambda}
      = y(Z_d+\delta_\lambda).
$$
左端对 $x$ 仿射，所以
$$
 K_F(x)-K_C(x)=y(\delta_F-\delta_C)
$$
直接给出 $x$ 对 $y$ 的仿射表达式。这里要求 $e_F,e_C$ 均不为零且 $K'_F-K'_C\ne0$。即使 $\delta_F=\delta_C$，仍可用该式确定常数 $x$。

现在选 $y$ 为未知量，令
$$
 \psi(y)=y(L_d+\delta_\lambda)-K_\lambda(x).
$$
前式保证两条谱线给出的 $\psi$ 一致。只要满足 $\psi=yb_2$，两条焦移约束就同时成立。第二节的行列式仍满足相同的次数限制，因为 $x,y$ 都是 $y$ 的仿射函数。于是只需解
$$
 Q_4(y)=yt A_n-\psi T=0.
$$
这个至多四次的方程仍有两个已知因子。直接展开，
$$
 e_\lambda Q_4=(L_\lambda T-t A_n)
   - (1+y e_\lambda)\big[(L_d+\delta_\lambda)T-t A_n\big].
$$
第一项被 $1+y e_\lambda$ 整除，证明与第三节相同。普通色散的 $e_F,e_C$ 不同，给出两个不同的因子。正则解只需检验
$$
 \frac{Q_4(y)}{(1+y e_F)(1+y e_C)}=0,
$$
其次数**至多为二**。根的物理回代仍按第四节和第五节。实际算法保留两条未化简焦移残差和两个原始功率残差，避免把清除分母产生的伪根计入。若已知原处方、各片折射率和输入参数均为十进制有理数，且二次项非零，则第二根也是有理数，可完全用整数运算检验。

该结论适用于被选定的六个坐标，给出几何生成器，没有约束边缘光线。若另行固定 Petzval、整机主面或实际像距，通常会产生超定条件。若谱线异常或 $K'_F-K'_C$ 极小，优先保留原始线性关系做隐式回代或换回第三节坐标。

## 7　主面三次反解的数值与有理数核对

[直接矩阵检验记录](runs/d5gc_cubic.json)和[余根判号记录](runs/d5gc_cubiccert.json)给出三个原始处方的结果。保留实际 $p,q$、总 Petzval、$\Phi_F,\Phi_C$ 和 $Z_F-Z_C$。三个精确三次式的余二次判别式均为正，给出两个不同的实余根。下表的 $x$ 是前片的 $\sigma_1$。

|起点|实际气隙 mm|d 线主面间隔 mm|原根 $x$|实余根 $x$|通过必要条件的余根|
|---|---:|---:|---:|---|---:|
|BPH5 与 D-ZPK1A-25|0.98205|−2.71953|0.131257|0.187313，1.235869|0|
|N-KZFS11 与 FCD505|1.01802|−2.45461|0.122885|0.167331，1.036861|0|
|N-KZFS11 与 K-GFK68|0.96823|−2.41187|0.122005|0.166270，0.922025|0|

六个余根都不满足前片中心厚度至少 2 mm。这个判定覆盖此三次反解的正则分支，固定的是每行单独的六个观测值。若更换玻璃或允许任一观测值移动，必须重新计算。数值回归另在锚点附近分别随机产生 1,024 组几何与目录折射率，全部 3,072 组在相对几何误差 $10^{-6}$ 内复原输入。该检查包括机械条件不成立的组合，只隔离代数实现问题。

下表用有理数直接切换两种机制，列出 F 减 C 的近轴后焦距差，单位 mm。第一项保留随波长变化的薄片表面倍率 $(1+D)$，冻结厚片功率修正因子和主面。第二、三项分别只恢复其中一种，最后一项完整恢复。中间各列用作机制诊断，不对应独立可制造处方。

|起点|两者冻结|恢复厚片功率|恢复主面移动|两者恢复|
|---|---:|---:|---:|---:|
|BPH5 与 D-ZPK1A-25|+0.476839|−0.045542|+0.503683|−0.018190|
|N-KZFS11 与 FCD505|+0.451109|−0.037487|+0.474597|−0.013616|
|N-KZFS11 与 K-GFK68|+0.445359|−0.038599|+0.469613|−0.013970|

即使焦差绝对值已到 14–18 μm，厚片功率改变造成的修正仍高达约 0.48–0.52 mm，而主面随波长移动带来的修正约 24–27 μm。这些机制共同参与抵消。根据薄片 Abbe 数排序或只给气隙增加正长度，均不能代替这种厚片响应。

## 8　薄片反转判据和厚片反解的同一个量

前文 $\mathcal P$ 表示 Petzval。以下无花体 $P$ 指三线相对部分色散 $(n_d-n_C)/(n_F-n_C)$。给定 $\sigma$，记
$$
 \Pi(\sigma)= P+\sigma\frac{P(1-P)}{V},
 \qquad V=\frac{n_d-1}{n_F-n_C}.
$$
它就是把 $D_\lambda$ 换成 $D_\lambda/(1+\sigma D_\lambda)$ 后的相对部分色散。由 $D_F=(1-P)/V$ 和 $D_C=-P/V$，第二节主面方程的行列式具有精确分解
$$
 \Delta=\frac{\Pi_1(x)-\Pi_2(y)}{V_1V_2}.
$$
展开可见，常数项来自 $d_F e_C-d_C e_F$，关于 $x,y$ 的线性项分别来自 $d_Fd_C(e_C-e_F)$ 与 $e_Fe_C(d_F-d_C)$。

[分离薄片的排序判据](D5GC_REVERSAL.md)比较的正是 $\Pi(0)$ 和 $\Pi(1)$。在 $V_1<V_2$ 的正常色散条件下，若两条 $\Pi$ 直线严格交于 $0<x=y<1$，则第一条在 0 处更低，在 1 处更高。因为交点上的 $\Pi=P+zP(1-P)/V$ 对 $P$ 严格递增而对 $V$ 严格递减，所以不能发生相反的顺序。这给出了反转判据在厚片方程中的另一个解释。这里的单调性使用 $V>1$，该条件覆盖实验目录。真实厚片不要求 $x=y$。若两个形状变量分别在矩形区间内，行列式是否能变号只需检查两个 $\Pi$ 区间是否重叠。

第六节的仿射关系另有一个可能的病态点。记
$$
 \chi=\frac{(n_F-n_d)(n_F-1)n_C}{(n_d-n_C)(n_C-1)n_F}.
$$
由于 $D_F v_F/(D_Cv_C)=-\chi$，有
$$
 K_F'-K_C'=0\quad\Longleftrightarrow\quad
 \frac{\Phi_F}{\Phi_C}=\frac{\chi_1}{\chi_2}.
$$
若左边的导数差太小，可以不以它为分母。把仿射约束写成 $a x-b y=z$，选择 $|a|,|b|$ 中较大的非零项作分母，即可在 $x$ 或 $y$ 坐标下解同一个二次问题。若 $a=0,b\ne0$，$y$ 固定，$W_F,W_C$ 成为常数。此时 $A_n,T$ 对 $x$ 都至多一次，所以方程本身已至多二次。若 $a=b=0$，则要单独检查 $z=0$ 是否成立，不能用两种常规坐标推断解的数量。

## 9　行列式消失时仍可回代

[焦面直接回代](d5gc_nopole.py)不除以 $\Delta$。三次问题中先由两色后焦差求
$$
 \psi=yb_2=\frac{L_F W_C-L_C W_F-\delta W_F W_C}{e_C-e_F}.
$$
二次问题中沿用第六节已知的 $\psi$。再令 $D_2=q(1+t)\psi-ty$，就有
$$
 b_2=\psi/y,\qquad a_2=\frac{t\psi}{D_2},\qquad
 A=\frac{ty\psi}{D_2},\qquad B=\frac{R_F-E_F A}{C_F}.
$$
只需 $D_2,y,C_F$ 非零即可从后焦差和 F 线功率求得 $A,B$，再用 C 线检查。尤其是
$$
 D_2(\Delta A-A_n)=ty\psi\Delta-A_n\big[q(1+t)\psi-ty\big]
 = ytA_n-\psi T .
$$
也就是说，第六节的四次分子不依赖于先假设线性方程组非奇异。原有推导在 $\Delta\ne0$ 的集合上成立，乘开后同一恒等式也适用于 $\Delta=0$。若 $\Delta=0$ 而 $A_n\ne0$，C 线检验一定失败。若两者同时为零，焦面条件可能恰好补回功率方程失去的独立信息。将这类材料和几何直接丢弃会漏掉可回代的解。

使用第二种回代时仍须满足 $x\ne0$、前片主面共轭分母非零、焦度非零等要求。后片前表面恰好为平面时可能有 $\psi=t=0$，此时直接公式不能给出 $a_2$。保留原来可用的 Cramer 回代并用未化简传递矩阵核验。所有条件都只用于确定参数是否良定义，不能保证实际通光。
