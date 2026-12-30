# 全部波长的近轴像面响应共用三个后片变量

沿用[后片反解](D5_RANK.md)的归一化。前片曲率 $c_1,c_2$ 以及厚度 $t$ 固定。系统在 d 线上焦距为 1，实际物理评分用全部视场、三种颜色共用的平面。下面只讨论高斯像面上的一阶响应。两个入射列分别取 $(1,0),(0,1)$。

## 三维仿射表示

两片的 d 线折射率为 $n,m$，任意考察波长为 $N,M$。设 $x=-(n-1)c_1,\ h=1+xt,\ u=x+(n-1)c_2h,\ v=1+(n-1)c_2t$。用下列三项编码后半部的几何自由度
$$
\begin{aligned}
B&=h+ug,\quad c=(m-1)c_3,\quad z=u-cB,\quad A=B+kz,\\
\ell&=(m+z)k,\quad \delta=c\ell,\quad
G=g\left(1+u-\frac{\delta}{m-1}\right),\quad
L=\ell+\frac{g\delta}{m-1}.
\end{aligned}
$$
末面曲率取 $c_4=-(1+z)/[(m-1)A]$。记
$$
a=(N-1)/(n-1),\quad \beta=(N-n)/[N(n-1)],\quad r=(M-1)/(m-1),\quad\gamma=1-r .
$$
设 $Y=(n-1)c_2t,\ X=xY$。第二面后的高度和光学动量行向量为
$$
\mathbf h_N=(1+(1+\beta)xt,\ nt/N),\qquad
\mathbf p_N=(a(u+\beta X),\ 1+(1+\beta)Y).
$$
逐面传递到 d 线的高斯像面，得到
$$
\boxed{\quad
\mathbf y=(1-r(1+u))\mathbf h_N+h\mathbf p_N
 +\gamma\left[-\frac rM\delta\mathbf h_N+\left(G+\frac L M\right)\mathbf p_N\right].
\quad}
$$
证明可以先将第三面前的高度写成 $\mathbf B_N=\mathbf h_N+g\mathbf p_N$，令 $\mathbf z_N=\mathbf p_N-r c\mathbf B_N$。到末面高度为 $\mathbf A_N=\mathbf B_N+(m/M)k\mathbf z_N$。传到像面得 $[1-r(1+z)]\mathbf A_N+A\mathbf z_N$。代入 $A,B$，按 $\mathbf h_N,\mathbf p_N$ 分组即得上式。三个变量在所有考察波长中通用。只用玻璃目录的三个离散波长时不需要色散展开。

## 反求全部近轴行

写目标 $\mathbf y=(O,I)$。利用前片传递矩阵的行列式为 1，分别对 $\mathbf p_N$ 和 $\mathbf h_N$ 取行列式
$$
O p_{N,2}-I p_{N,1}=1-r(1+u)-r\gamma\delta/M,\qquad
M(I h_{N,1}-O h_{N,2}-h)/\gamma=MG+L.
$$
第一式在 $(u,Y,X,\delta)$ 中是仿射约束。F 和 C 两条方程一般留下一个仿射二维平面。特选两坐标后解另两项，或先指定 $x,u$ 代入 $X=xY$。一般情形下 $x=X/Y$ 且 $t=Y/(u-x-X)$。第二式由两个波长解 $G,L$。然后
$$g=\frac{G}{1+u-\delta/(m-1)},\quad
\ell=L-g\delta/(m-1),\quad c=\delta/\ell,\quad k=\ell/(m+z).$$
分母接近零或两色方程接近相关时需要重选参数。恢复全部近轴读数也不保证空间、厚度或材料符号正确。

[存档核对](runs/d5_linearRows.json)采用七个坐标选择。并集在最大归一化几何误差 $10^{-6}$ 以内复原了 16,001 份中的 15,999 份，另两份的偏差也记录在档。在[真实换料初筛](runs/d5_linesA.json)中，强制全部响应相同会使不少配对只能通过非物理几何匹配。

## 只约束两条谱线差值

固定前片，给定两列各自的 F−C。令 $\delta=d_0+d_1G,\ L=l_0+l_1G$，保留气隙 $g$ 自由，写
$$
\begin{aligned}
P_0&=1+u-d_0/(m-1),\quad a_g=1+d_1g/(m-1),\quad d_g=d_0+d_1(1+u)g,\\
V&=a_g l_0+l_1 P_0 g-g d_g/(m-1),\quad Z=uV-d_g B,\\
M_1&=m V+Z,\quad N_1=a_g B M_1+Z V.
\end{aligned}
$$
则 $G=P_0g/a_g,\ \ell=V/a_g,\ c=d_g/V,\ z=Z/V,\ k=V^2/(a_g M_1),\ A=N_1/(a_g M_1)$。代入逐面像差，把相近的大量先在公式中约掉，得到球差或彗差分子至多六次、组合 $uQ-vS$ 至多五次，公分母 $a_g V^2$。Petzval 和分子至多四次，分母 $N_1$。[代码](d5_affineback.py)直接构造系数，并避免先除以后片前的 $u$。[16,001 个已知处方检验](runs/d5_backLine.json)保留了取根误差的分布。

若希望同时兼顾球差、彗差、像散、场曲和四项光谱响应，[八项平方和](d5_line8.py)的驻点可由一个最高 26 次的多项式提议。在 $V$ 接近零的位置，直接求展开式容易因相消而失去有效位数。[12,272 份对照](runs/d5_stableLine.json)中，展开导数与原式复步长导数的最大归一化差异约 29.8。保留各因子后约 $2.51\times10^{-7}$。所以每次实际修正还要在逐面表达式上计算并要求能量下降。

## 对照与局限

[两组锚点的选材](runs/d5_backScan.json)沿用每组 14,000 对玻璃。30 组各 40 份候选，每份 858 次，在同一 CPU 单线程 FP64 上共 1,029,600 次候选评估，提案与最终核对另计。[同预算结果](runs/d5_backEqual.json)中，新增的前片固定路线在加密重追后最好约 0.00482866205。包含已有的四项几何条件作对照时，由该对照胜出，[原版复评](runs/d5_bestBackEqual_checked.json)为 0.00469092254827。新仿射关系降低了反算难度，但没有带来更低的正式分数。

[合并版实现](d5_affine.h)将两列色差消元与低次求根在每个配对内完成，供单线程和 CUDA 使用。[单核复核](runs/d5_fastKnown.json)里，四种条件各 16,001 个输入，实根数量逐例等于独立 NumPy 建模的结果。多项式根仍须逐面光学检查。小分母附近的根、偶重根和限定范围外的根都可能漏掉。

