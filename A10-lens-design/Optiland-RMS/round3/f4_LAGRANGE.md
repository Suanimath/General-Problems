# 第 1 题，拉格朗日乘子法与局部物理下界

[新处方](models/f4c.optiland.json) · [冻结评分器报告](models/f4c.report.json) · [独立复评](runs/f4c_verified.json) · [原始与对偶变量](runs/f4c_kkt.json) · [灵敏度与二阶检查](runs/f4c_local.json)

## 当前成绩

[2026 年 12 月 28 日 00:11 UTC 快照](../../Optiland-Results/snapshots/20261228T0011Z.json)中，[RMS 第一名](https://www.optiland.org/competitions/minimize-rms-spot-size)的页面数值为 0.0000455002。页面数据保留十位小数。按相同精度取整，以下三个新文件均与这条记录相同。没有在网上提交，无法从显示的分数判断实际排序。

| 文件 | 冻结评分器 | 综合 RMS，µm |
| --- | ---: | ---: |
| [已交 Fixed2](models/fixed2.report.json) | 0.000045501026551408936 | 0.168636121856 |
| [f4a](models/f4a.report.json) | 0.00004550020863545708 | 0.168634606167 |
| [f4b](models/f4b.report.json) | 0.00004550020037599399 | 0.168634590861 |
| [f4c](models/f4c.report.json) | **0.00004550020015534608** | **0.168634590453** |

相对已交版，f4c 减少 0.0018162% 的评分，综合几何 RMS 减少约 0.0015314 nm。它与榜首显示值相差约 $1.5535\times10^{-13}$，比显示值略高。三份处方都在独立空目录用未修改的 v2.1.0 命令行重新导入。每份含 57,645 条验证光线，解析后的完整报告与存档相同。[独立 C++ 光线追迹](physical_check.cpp)从报告反读每个半径、厚度、折射率、口径和像面。独立的 32 环、128 方位旋转光瞳重追给 f4c 的分数为 0.00004550020015483726，五个视场中最大的 RMS 之差低于 $4.68\times10^{-12}$ µm。

f4c 保留了原有六块玻璃和第三片后表面的物理光阑。最小轴向气隙约 $10^{-10}$ mm，最小边厚大于 1 mm，F 数低于 4.08。额外的[全半径光瞳检查](runs/f4c_rim.csv)覆盖 141 个视场、三个波长和 1,440 个方位，共 609,120 条光线。非光阑面的最小净空约 $9.71\times10^{-10}$ mm。优化后的余量只服务于名义几何光学模型，明显小于现实公差。几何收益不能解释为实际衍射像质改善。

## 把八个约束作为方程求解

记评分 $M$，目标取 $J=625M$，单位为平方微米。使用五个规定视场，每场内三色共享一个质心，积分节点为 16 环和 64 方位。两步旧程序所得 f4a、f4b 作为起点，分别使用 0.2 nm 和 0.01 nm 的气隙下限。在 [f4c 的系统中](f4_kkt.cpp)，最小中心厚度、边厚、空气段、后焦距、焦距分别留 $10^{-10}$ mm，总长留两倍，F 数向下留约 $10^{-11}$，非光阑面的物理口径在完整光线足迹上增加 $10^{-9}$ mm。处方末位舍入和官方瞄准带来的实际余量直接见原始报告。

优化变量共 25 个。固定内部坐标中第一面曲率以消去整体尺度，选取其余 11 个曲率、前 11 个轴向间隔、离高斯像面的偏焦量、目标 EFL 和 F 数。将 d 线近轴矩阵第一列记作 $(A,C)$。在未缩放的最后一个折射面后，按 $s=-fC$ 将全部长度乘以 $s$，全部曲率除以 $s$，保证焦距为 $f$。物理光阑半径为 $a=A_{\rm stop}f/(2N)$，$A_{\rm stop}$ 是单位高度准直入射光在光阑面的近轴高度，$N$ 是 F 数。缩放后的数值自变量见[求解器](f4_kkt.py)。

每条入射光的两个初始横坐标 $b$ 由光阑交点方程 $F(b,x)=P_{\rm stop}(b,x)-a(x)p=0$ 决定，其中 $p$ 是固定的单位光瞳节点。对于传感器交点或机械半径 $Y$，用隐式求导
$$
D_xY=Y_x-Y_b F_b^{-1}F_x.
$$
球冠求交和斯涅尔折射采用一阶自动微分。求导时没有将瞄准结果或通光口径当成常数。局部解在首面和第十面的最大半径均由 14° 的 C 光子午边缘光线决定，另以全边缘追迹检查。外侧几何约束与每条验证光线均由原评分器复核。

定义各物理约束的余量为 $c_i(x)\ge0$，求解时的保留量为 $b_i$。取 $A=Dc$，有
$$
\mathcal L=J-\lambda^\top(c-b),\qquad
\begin{pmatrix}H&-A^\top\\-A&0\end{pmatrix}
\binom{\Delta x}{\Delta\lambda}
=\binom{-\nabla J+A^\top\lambda}{c-b}.
$$
$H$ 用拉格朗日函数梯度的中心差分和 Richardson 消去估计。用 f4b 的活动集和初始形状处的矩阵预估，随后在完整光瞳上重算残差。解线性方程后做扩展精度残差修正。执行两次原始和对偶变量的联合更新后，活动等式最大绝对残差为 $1.13\times10^{-17}$ 以内，驻点残差无穷范数小于 $1.43\times10^{-11}$，最大互补乘积小于 $6.50\times10^{-21}$，没有负乘子。导出内部变量再反读后，这三项分别小于 $3.08\times10^{-15}$、$1.72\times10^{-10}$ 和 $6.85\times10^{-18}$。这些残差针对保留量 $b$，不把原比赛的边界松动为负值。


在保持活动集不变的可微分支上，最小化后的目标对约束保留量的导数为 $\mathrm dJ_*/\mathrm db_i=\lambda_i$。[独立灵敏度核验](f4_local.py)对七个长度约束逐项提高 $10^{-6}$ mm 的余量，对 F 数上界向下收紧 $10^{-7}$，每次从原解重新求解。下列面号从 1 开始，导数是 $J$ 的每 mm 增量，F 数按单位变化计。要得到分数 $M$ 的导数均需再除以 625。

| 收紧的约束 | 乘子 | 重解所得单边差商 |
| --- | ---: | ---: |
| 首片边厚 | 0.000412733505 | 0.000412733559 |
| 第 6 与 7 面中心间隔 | 0.001144452470 | 0.001144453060 |
| 第 10 与 11 面边缘间隔 | 0.001196166434 | 0.001196167273 |
| 第六片中心厚度 | 0.001094444610 | 0.001094445474 |
| 后焦距 | 0.003286762414 | 0.003286763114 |
| 总长上限 | 0.000579041306 | 0.000579041740 |
| 焦距下限 | 0.001368268845 | 0.001368270158 |
| F 数上限 | 0.034686885713 | 0.034686889252 |

最大相对误差小于 $9.60\times10^{-7}$。若把两个空气间隔余量都从原来的 0.2 µm 收至近零，按最终乘子预测，仅这两项可降低约 $7.49\times10^{-10}$ 分。这解释了大部分实际降幅。后续再降低全部余量和物理口径的附加量，沿同一活动分支重解所得接触极限约为 0.0000455002001516094，相对当前实数计算仅约 $3.31\times10^{-15}$ 分的余地。该极限求解用于分析，没有导出跨过边界的镜头。

在 25 个变量上，八条活动行线性独立。在 17 维切空间中，用三个差分步长 $2\times10^{-6}$、$10^{-6}$、$5\times10^{-7}$ 与扩展精度重算拉格朗日矩阵。两次 Richardson 外推的谱范数差为 $4.34\times10^{-6}$，所得最小特征值约 0.0068967，最大特征值约 $2.15\times10^6$。这是局部二阶数值证据。下一节独立构造下界，无需假定该数值 Hessian 在邻域内正定。

## 原始几何变量上的对偶下界

考虑上述相同六块玻璃、相同实体光阑面、相同 16 环和 64 方位的实数几何模型。以导出的每个有符号球面半径 $R_i$、各面之后的 12 个间距 $d_i$（含像距）和实际光阑半径 $a$ 为基准。改动范围是

$$
R'_i=R_i(1+u_i),\qquad d'_i=d_i+10u_{12+i}\ \mathrm{mm},
\qquad a'=a+6u_{24}\ \mathrm{mm},\quad \|u\|_\infty\le w,\quad i=0,\dots,11 .
$$

下界只涉及与当前解相连并由下述区间瞄准核实的光路分支。保留完整的计分光线，机械余量仅保留八条必要约束，其余限制放宽。输入半径、材料折射率、瞳点和积分权重按二进制浮点常数对应的实数取值，在实数中归一化权重。每个视场单独去掉三色共用质心。入射角用 Machin 恒等式和有理 Taylor 级数包围。计算包含评分的 15,360 条光线和对两侧子午边缘取样的 30 条辅助光线。

**两条足迹条件。** 用实际射到第 1 面和第 10 面的光线下界相应的机械半径。此处两条光线取 14° C 光的相反侧子午方向。第 10 面后所选光线的横向位置与出射横向方向的内积在整个盒内为正，在空气中向前传播到第 11 面时半径只会增大。因此两个镜坯公共机械半径至少为该光线在第 10 面的半径。在这两个检验处，前一面曲率大于后一面，间隔随径向坐标非增，因而真实可行设计必满足在这些光线半径处的间隔下限。这一构造允许其他光线成为更大的口径决定者。

**瞄准分支。** 对每条光线求一个近似入射坐标 $b_0$。在两个入射截距偏差均不超过 $80w+10^{-11}$ mm 的盒内，用区间一阶导数包围 $F_b,F_u$。以常数矩阵 $P$ 近似逆，检验 $b-PF(b,u)$ 映入同一盒内，且 $\|I-PF_b\|_\infty<1$。由压缩映射原理，对每个参数点存在唯一的盒内根。参考点的瞄准误差由平均雅可比矩阵求逆包围。更远的瞄准分支不包括在内。

**分数的仿射下支撑。** 设 $y$ 为当前光线的传感器落点，$y_0$ 为参考落点，$\bar y_0$ 为同场三色参考质心。各光线权重 $\omega$ 包含场权、波长权及毫米至微米的平方换算。去质心的加权平方范数为凸二次型，所以
$$
J(y)\ge J(y_0)+2\sum_j\omega_j(y_{0j}-\bar y_{0j})^\top(y_j-y_{0j}).
$$
在可行点有 $J(y)\ge J(y)-\lambda^\top c$，这里采用原始物理约束，$\lambda$ 取上节得到的非负常数。下界的有效性不需要这些乘子恰好最优。

[区间计算](f4_bound.cpp)直接用一阶导数包围右侧的每个变化量。[更紧的计算](f4_dual.py)将每个光线操作单独引入等式和一个伴随乘子。对于乘法 $z=xy$，精确线性化余项是 $\delta x\,\delta y$。倒数 $z=1/x$ 的余项为 $z_0^2 z(\delta x)^2$，平方根 $z=\sqrt{x}$ 的余项为 $-(\delta z)^2/(2z_0)$。将终值改写为 $Y-\xi^\top F$，在瞄准等式成立时任意 $\xi$ 都保持终值。选择接近隐式消元的 $\xi$，按相反顺序累计每个局部余项乘以伴随系数绝对值。保留没有完全相消的两个截距系数及中心求根误差。最终计算得到
$$
J(u)\ge L_0+\sum_{i=0}^{24} g_i u_i-\varepsilon
\ge L_0-\sum_{i=0}^{24}|g_i|w-\varepsilon .
$$
$L_0$ 是原始物理约束对偶式在参考点的值。$g_i$ 用区间包围并取绝对值上界，$\varepsilon$ 累计所有局部余项。参考状态用二进制 128 位浮点包围，导数区间用双精度向外扩大，编译时禁止乘加缩并与快速数学选项。

| 口径必要条件 | $w$ | 最小化分数的下界，向下截取 |
| --- | ---: | ---: |
| [按 0.999999 规定边缘点，直接计算](runs/f4bdRule1.json) | $10^{-9}$ | 0.0000455001662686 |
| [按 0.999999 规定边缘点，逐项消元](runs/f4duRule75.json) | $7.5\times10^{-8}$ | **0.0000455001527058** |
| [要求半径 1.0 的两条边缘光线通过](runs/f4duFull4.json) | $4\times10^{-9}$ | **0.0000455002000282** |

第二行的间距半宽是 0.75 nm。其下界高于 0.00004550015，所以在这个盒内，仅靠这六块玻璃和这条光路分支，不能把实数分数降到明确低于网页值一个末位所需的区间。第三行对完整口径施加了更强条件，检查区域更小。它说明在该小盒内，分数还高于 0.0000455002。两份结果已再运行并逐字节核对。上述界不覆盖其他玻璃、其他光阑、远处形状，也不认证网站浮点程序的舍入和分支。


### 将所有半径和间距改用相同的毫米半宽

[进一步收紧](f4_paired.py)使用了两个几何事实。首先，截距需要满足同一个瞄准方程。沿近似中心到待检根的线段，把雅可比矩阵积分写作带横线的平均导数，有
$$
\delta b=-\overline{F_b}^{-1} F_0-
         \overline{F_b}^{-1}\overline{F_u}\,u = X+Bu.
$$
矩阵的各元素均由已验证的包围盒给出。对于任意标量中间值 $z$，以
$$
|\delta z|\le |\overline{z_b}X|
 +\sum_j |(\overline{z_u}+\overline{z_b}B)_j|w_j
$$
收紧各个乘积、倒数和开方的余项。其次，传感器的横纵坐标由同一个光路计算。若某个局部余项 $e$ 的两个伴随系数为 $(a_x,a_y)$，凸下支撑的方向为 $(v_x,v_y)$，则它给总下界带来的损失至多为 $|v_x a_x+v_y a_y|\,|e|$。先合并两个方向，避免把同一余项的正负作用分别计入。在原来的 $w=7.5\times10^{-8}$ 盒上，验证所得[总损失](runs/f4pairCheck.json)从约 $4.53\times10^{-11}$ 降到约 $2.57\times10^{-12}$。直接把 $w$ 放大四倍时，[这个界](runs/f4pairRule.json)低于分辨阈值，不能给出排除结论。

另一种更容易比较的区域是 25 个物理长度各自独立变化，统一限于 $\pm h$ mm。这里令 $w_j=h/|R_j|$、$w_{12+j}=h/10$ 和 $w_{24}=h/6$ 并做向外取整，瞄准截距半宽为 $3h+10^{-11}$ mm。这个区域与前述按相对半径限制的区域不同。将来修改曲率时，可由 $R=1/c$ 检查是否仍在此范围内。

| 区域和通光条件 | 下界，向下截取 | 最大收缩率 | 映入盒的最大比值 |
| --- | ---: | ---: | ---: |
| [所有长度 ±3 nm，按规则边缘点](runs/f4pairAbsolute.json) | **0.0000455001681090** | 0.000105 以下 | 0.774 以下 |
| [所有长度 ±0.18 nm，要求完整口径](runs/f4pairAbsoluteFull.json) | **0.0000455002000585** | 0.00000625 以下 | 0.774 以下 |

这两次计算仍涉及全部计分光线，各自给出 15,390 个瞄准盒的收缩和自映射检查。在固定玻璃和物理光阑分支上，第一行排除了通过这一区域内的几何改动把实数得分降到 0.00004550015 以下的可能，第二行排除了降到 0.0000455002 以下的可能。没有对外部排行榜原始分数作任何假设。

两份统一长度区域的结果均独立重算并比对了全部输出字节。[接触条件检验](f4_tangent.py)还取每个切向特征方向的正负扰动，用法向 Newton 步重新满足八条等式。对两个步长直接重追光线求目标的二阶中心差分，外推后的 17 个方向均为正，与拉格朗日矩阵预测的最大相对误差小于 $4.41\times10^{-7}$。另取最大物理长度变化约为 2.90 nm 的 34 个点核对第一个区间下界。共 [102 个扰动点](runs/f4tangent.json)，最大活动等式残差约 $9.61\times10^{-16}$，独立偏转光瞳重追与局部程序的得分最大差约 $2.59\times10^{-16}$。这些重追是对计算的数值检查，区间结论本身并不依赖扰动抽样。

## 对其他结构的检验

这一节里的量都用于筛选。各分支用软罚项处理不等式，终点即使重追到 16×64，也可能因几何余量略为负、通光不足、额外视场畸变超限等原因不能参赛。正式分数只列在第一节。经过约束精修的 f4c 仍然是这组实验确认的最好结果。[汇总检查](f4_audit.py)逐一核对已评测镜头与记录文件的 SHA-256、五场分数、区间复本及筛选数量，保留[可机读结果](runs/f4_audit.json)。

**从切空间离开原解。** [分支程序](f4_branch.py)为每个阶段计算真实瞄准后的光线残差、雅可比矩阵 $R$ 和 Gauss–Newton 矩阵 $H=2R^\top R$。对线性化的机械限制 $c+A\Delta$，使用阻尼 $\mu>0$ 和可消元的平方罚项 $\rho\|[c+A\Delta]_-\|^2/2$。令 $Q=H+\mu I$，在非负乘子空间最小化
$$
\frac{1}{2}\nu^\top(AQ^{-1}A^\top+I/\rho)\nu+(c-AQ^{-1}g)^\top\nu,\qquad
\Delta=Q^{-1}(-g+A^\top\nu).
$$
迭代中按实际下降量修正阻尼。沿约束 Hessian 的全部 17 个切向特征方向分别向正、负两侧移动，初始化轨迹时用附加的平方项约束位移，再放开这一项重解。共记录 338 个变形点，92 次放开，其中 82 次回到距原解 $10^{-6}$ µm 以内的综合 RMS。

**不同的实体光阑。** 先用两个面的截距加权来构造从原光阑到新光阑的连续路径，同样加权近轴高度以保持 F 数。只有两端有实际的光阑面。在[球面试验](runs/f4stopA.json)中从第 6 面出发，遍历 12 个目标。到达的其他端点为第 5、7、8 面，筛选 RMS 约为 0.172741、0.178758、0.745022 µm。路径未能到达其他端点只说明当前算法失败。另把光阑换成[空气中的平面](f4_plane.py)，在相邻两个轴向顶点之间引入可变坐标 $\tau\in[0,1]$。若折射后光线在下一顶点平面的截距为 $(x,y)$，方向为 $(u,v,w)$，空气间隔 $d$，则瞄准截距取 $(x,y)-(1-\tau)d(u,v)/w$。导数包含 $\tau$ 和两侧曲面的弧矢净空。由两种种子各尝试五处气隙，完成的路径中最低为约 0.172612 µm。

[虚拟光阑试验](runs/f4virtual.json)有一个值得区分的结果。把第 6 面与第 5 面的截距分别乘以 $1-\alpha$ 和 $\alpha$，通过乘子计算的最优值偏导 $J_\alpha-\lambda^\top c_\alpha$ 在原点约为 $-2.7434\times10^{-4}$ µm²。重新优化后，在 $\alpha\approx0.10316$ 得到约 0.168592 µm 的低值。**这个点不是一个物理光阑，不满足参赛定义**，没有将它导出或用来申报成绩。它提示限制来自光瞳映射与实际折射面形状之间的联系。为了检验同样的映射能否通过真实表面弯曲近似实现，[弯曲试验](f4_contacts.py)还在第 6、8 面改变曲率，用相邻面的曲率补偿 d 线折射力再放开其他变量。设空气层两侧玻璃折射率为 $n_L,n_R$，则
$$
\Delta c_R = \frac{n_L-1}{n_R-1}\Delta c_L
$$
使两折射力之和保持不变。在空气间隔为零时这保持该二面组合的近轴矩阵。有限间隔时另存实际矩阵误差。


**三面传输矩阵与 Petzval 和。** [三面变换](f4_trisurf.py)用光线坐标 $(y,n\theta)$。选任意三个面，在这三个面内分别调整两段间距，在改玻璃时额外抵消约化厚度转换导致的总长变化。先保持 d 线折射力和各段约化厚度，把两个调整量记为 $t$ 和 $\ell-t$。选中面之间的两段传播矩阵为
$$
U=\begin{pmatrix}a&b\\c&d\end{pmatrix},\qquad
V=\begin{pmatrix}e&f\\g&h\end{pmatrix}.
$$
每段仅有一个可变距离，所以矩阵元素都是 $t$ 的仿射函数。希望保留的原矩阵为
$$
\begin{pmatrix}A&B\\C&D\end{pmatrix}
=R(q_3)V R(q_2)U R(q_1),\qquad
R(q)=\begin{pmatrix}1&0\\-q&1\end{pmatrix}.
$$
在 $Bbf\ne0$ 的分支上，按第二列和第一行求解
$$
q_1=\frac{Ba-f-Ab}{Bb},\qquad
q_2=\frac{eb+fd-B}{bf},\qquad
q_3=\frac{Bh-b-Df}{Bf}.
$$
行列式为 1 保证剩余的 $C$ 也吻合。为保持全系统的 Petzval 和 $\sum q_i/(n_{i-1} n_i)$，代入上式，乘以 $Bbf$，得到次数至多为 2 的多项式。这样可直接跳到同一低阶光学性质下不同的几何根。代码用完整矩阵乘积独立验证后再追迹。两种材料和光阑组合分别得到 277、259 个通过代数检查的根，其中 225、210 个粗追迹为有限值。f4c 组的矩阵最大元素误差约 $9.46\times10^{-13}$。另一个种子组含较接近奇点的根，最大约 $3.28\times10^{-9}$。其中一些几何解与原形状相当接近，不能按根的个数推断有多少独立的极小值。

[离散换材](f4_transfer.py)将上述三面变换用于玻璃位置互换、相邻光谱及其他光阑下的候选。换材后先按三色近轴误差和低阶非线性追迹筛选，每种处方留下至多三个形状。另用[光谱补偿选材](f4_colour.py)及[约束弯曲选材](f4_bendglass.py)在 1,500 组不同 F、d、C 折射率间搜索。后者从 36 个弯曲后的形状出发，在一阶响应的几何消元中对指定面的 d 线折射力变化施加惩罚，换材后重新放开形状做物理追迹。下面的“完成”仅指到达最后的 16×64 筛选网格。

| 额外检验 | 非线性起点 | 完成 | 最低筛选 RMS，µm |
| --- | ---: | ---: | ---: |
| 其他球面光阑与换材 | 384 | 228 | 0.170429437 |
| 空气中平面光阑与换材 | 280 | 200 | 0.172612042 |
| 三面几何变换，不换材 | 150 | 147 | 0.168634590 |
| 三面几何变换，同时换材 | 498 | 330 | 0.168882028 |
| 经过约束弯曲的换材 | 400 | 380 | 0.168882028 |

这几组试验不是全空间枚举，起点会部分重合，少数与 f4c 很接近的低值仍有软约束越界。不能把这些数值当作另一个合格成绩。


[权重与规格的连续回路](f4_loops.py)又将五个视场、三色权重、视场角范围、入瞳半径和玻璃色散逐步带离原值，再沿相同或不同的路径回到起初的规格。这样可暴露在接近单色、窄场或慢光束时才出现的形状变化。两种初值共 80 条路径重回原规格，均完成最终网格复测。中间任何减小孔径、修改色散或改变权重的结果均不参与排名。

### 同心球面空气层

[四面变换](f4_shellblock.py)检验另一类结构。取任意两相邻的玻璃片，设折射率分别是 $n,m$，约化厚度为 $l,r$，空气隙为 $g$。保持四面总轴向长度 $nl+g+mr$ 和原有 d 线传输矩阵 $M$。约束两侧球面同心，相邻半径为 $R$ 和 $R-g$，令 $\alpha=1-n,\ \beta=m-1$。两片的外表面折射力不改变矩阵右上角 $B=M_{12}$，于是有
$$
B=(1-gp)l+g+r\left[(-p-q+gpq)l+1-gq\right],
\qquad p=\alpha/R,\quad q=\beta/(R-g).
$$
选定轴向厚度分配后，记 $h=l+g+r-B$。消去分母得到
$$
hR^2-[hg+g\alpha l+rl(\alpha+\beta)+rg\beta]R+
        g^2\alpha l+rl\alpha g(1+\beta)=0.
$$
对每个实根用 $M_{11}, M_{22}$ 还原两侧的外表面折射力，再验算实际矩阵、总长和同心性。两种初值分别遍历五个空气隙，更换相邻材料，粗追迹后每种玻璃和半径符号各留至多一个种子，共保留 477 和 421 个。矩阵最大元素误差小于 $2.85\times10^{-14}$。每组放开同心性等辅助条件重解 150 个起点，分别有 75、53 个到达最终筛选网格。没有得到比 f4c 更好的可提交处方。

## 重放

先按[环境说明](REPRODUCE.md)配置 CPython 3.12、NumPy、SciPy、v2.1.0 和对应固定版 Optiland，指定 `RELEASE` 及 `PYTHON` 的绝对路径。原始评分只需锁定的 Python 依赖。独立追迹与局部计算还用到 g++、libquadmath 和至少 64 位有效尾数的 `long double`。下面针对当前 Linux 设备的守护程序需要 NVML、可读的 CPU 温度传感器与可用的 20 号逻辑核。所有新增数值实验均走单核、低优先级和温度保护。采样时 NVML 报告 GPU 忙，本组没有启动 GPU 实验。

在 `round3` 目录执行。独立 CLI 复评以 `RELEASE` 中未经修改的脚本为准。`f4_verify.py` 另会复编译本地追迹器并刷新相应的复核文件，`f4_audit.py` 检查本组已有记录。若只需核查正式镜头，运行第一组命令即可。

```bash
export PYTHONPATH="$RELEASE:$PYTHONPATH"
export DEVICE_RMS=cpu RMS_CORE=20 SLOT=11 RMS_DUTY=.16
f4_guarded_job() {
    "$PYTHON" ../../Optiland-Doublet/guard.py "$@"
}
f4_guarded_job f4checkLens f4_verify.py f4c
f4_guarded_job f4checkData f4_audit.py
```

在工作副本中重新求解，以下用新文件名，避免覆盖已确认的模型。前两次 `reserves.py` 是旧版 SLSQP 的初值改进，最终 32 步均到达迭代上限，[原始记录 A](runs/f4ar.log)和[记录 B](runs/f4br.log)可查。后续的原始和对偶残差由新的求解器单独计算。迭代日志中的小光瞳网格数值不能作为比赛成绩。

```bash
f4_guarded_job f4makeTrace build.py
f4_guarded_job f4makeFine finebuild.py
f4_guarded_job f4makeReserve reserves.py build
RIM_SCALE=1.0000003 RIM_EXTRA=.000001 f4_guarded_job f4makeA reserves.py \
    models/fixed2 models/f4ReplayA .0000002 .0000002 0 4.07999998
RIM_SCALE=1.0000000005 RIM_EXTRA=.000000003 f4_guarded_job f4makeB reserves.py \
    models/f4ReplayA models/f4ReplayB .00000001 .00000001 0 4.079999999
f4_guarded_job f4makeNewton f4_kkt.py build
f4_guarded_job f4resolve f4_kkt.py solve f4ReplayB f4ReplayC
f4_guarded_job f4export submit_local.py models/f4ReplayC
f4_guarded_job f4recheck f4_verify.py f4ReplayC
f4_guarded_job f4sensitivity f4_local.py f4ReplayC
```

为检查原始镜头的局部下界，可直接使用归档的 `models/f4c.report.json` 和 `runs/f4c_local.json`。`runs` 中的 C++ 派生源和动态库均可由下列命令重建。独立重放时可以更换输出名，但请保留 `f4` 前缀。

```bash
f4_guarded_job f4makeProof f4_bound.py build
f4_guarded_job f4proofDirect f4_bound.py f4c f4Proof1 1e-9 16 64 rule
f4_guarded_job f4makeDual f4_dual.py build
f4_guarded_job f4proofDual f4_dual.py f4c f4Proof2 7.5e-8 16 64 rule
f4_guarded_job f4proofFull f4_dual.py f4c f4Proof3 4e-9 16 64 full
f4_guarded_job f4makePaired f4_paired.py build
f4_guarded_job f4proofPaired f4_paired.py f4c f4Proof4 3e-7 16 64 rule
f4_guarded_job f4proofPairedFull f4_paired.py f4c f4Proof5 1.6e-8 16 64 full
f4_guarded_job f4proofAbsolute f4_paired.py absolute f4c f4Proof6 3e-6 16 64 rule
f4_guarded_job f4proofAbsoluteFull f4_paired.py absolute f4c f4Proof7 1.8e-7 16 64 full
```

以下在已经包含 `models/f4c.json`、`runs/f4c_local.npz`、`models/stop10.json` 和 `models/stop12.json` 的独立工作副本中重放探索过程。会刷新相应试验记录，需要保留原始数据时请另存工作副本。程序顺序也是派生源之间的依赖顺序。这里的 `submit_local.py` 仅用于前面的本地导出，没有向网站提交。

```bash
f4_guarded_job f4rKKT f4_kkt.py build
f4_guarded_job f4rContact f4_tangent.py f4c f4tangent
f4_guarded_job f4rBranch f4_branch.py build
f4_guarded_job f4rProfileA f4_branch.py profile f4eigenA 0 3
f4_guarded_job f4rProfileB f4_branch.py profile f4eigenB 3 9
f4_guarded_job f4rProfileC f4_branch.py profile f4eigenC 9 17
f4_guarded_job f4rStops f4_branch.py stops f4stopA
f4_guarded_job f4rChroma f4_colour.py build
f4_guarded_job f4rDesignA f4_colour.py design stop10 f4coA
f4_guarded_job f4rDesignB f4_colour.py design s4 f4coB
f4_guarded_job f4rDesignC f4_colour.py design stop12 f4coC
for i in A B C
do
    f4_guarded_job "f4rSpectrum$i" f4_colour.py run "f4co$i" 0 128 a
done
f4_guarded_job f4rAir f4_plane.py build
f4_guarded_job f4rVirtual f4_contacts.py virtual f4virtual
f4_guarded_job f4rMove f4_loops.py build
f4_guarded_job f4rTriA f4_trisurf.py scan f4c f4triplet 90
f4_guarded_job f4rTriB f4_trisurf.py scan stop10 f4tripletB 60
for i in A B
do
    key=f4c
    base=f4bend
    if [ "$i" = B ]
    then
        key=stop10
        base=f4bendAlt
    fi
    f4_guarded_job "f4rThrough$i" f4_plane.py through "$key" "f4pl$i"
    f4_guarded_job "f4rPlan$i" f4_plane.py design "$key-5" "f4pc$i"
    f4_guarded_job "f4rAirRun$i" f4_plane.py run "f4pc$i" 0 140 a
    f4_guarded_job "f4rStart$i" f4_transfer.py prepare "$key" "f4trans$i" 5
    f4_guarded_job "f4rFirst$i" f4_transfer.py refine "f4trans$i" 1 a
    f4_guarded_job "f4rSecond$i" f4_transfer.py refine "f4trans$i" 2 b
    f4_guarded_job "f4rThird$i" f4_transfer.py refine "f4trans$i" 3 c
    f4_guarded_job "f4rBend$i" f4_contacts.py shape "$key" "$base"
    f4_guarded_job "f4rShift$i" f4_bendglass.py design "$base" "f4bg$i" 200
    f4_guarded_job "f4rNow$i" f4_bendglass.py run "f4bg$i" 0 200 a
    f4_guarded_job "f4rPath$i" f4_loops.py "$key" "f4loop$i"
    f4_guarded_job "f4rRing$i" f4_shellblock.py prepare "$key" "f4shell$i" 6 150
    f4_guarded_job "f4rRerun$i" f4_shellblock.py run "f4shell$i" a
done
```
