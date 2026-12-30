# 两片玻璃换料时怎样保留一阶色差

这里讨论双片的球面反解。统一使用 [D5_QUINT](D5_QUINT.md) 的坐标，空气隙、两材料的 d 线约化厚度都用 d 线焦距作单位。目标是找到不同的起点。所有光阑都必须用相应的真实瞄准复算。色差响应、Petzval 和局部拟合代价都不能当作合格得分。

## 分开计算两片玻璃的贡献

设 d 线折射率为 $n,m$，三段长度为 $h,g,k$。平行基光线在四面后的动量为 $x,u,z,-1$，四面高度为 $1,H,B,A$。第三面前的近轴矩阵为 $(B,b;u,v)$，行列式为一。于是
$$
H=1+hx,\quad B=H+gu,\quad b=h+gv,\quad A=B+kz,
$$
$$
Q_1=-x,\quad Q_2=vx-u,\quad Q_3=(u-z)/B,\quad Q_4=(1+z)/A,\quad
P=(Q_1+Q_2)/n+(Q_3+Q_4)/m .
$$

以 d 线高斯像面为固定参考，微分其传递的第一行。入射基向量为 $(a,\bar a)$ 和 $(w,\bar w)$，取该面前后的介质折射率为 $n_i,n_o$、曲率 $c$。玻璃扰动沿该面的贡献为
$$
-\left(\frac{\delta n_o}{n_o}-\frac{\delta n_i}{n_i}\right)
 (w+n_i c a)\,(a,\bar a).
$$
这来自折射与传播矩阵的乘积微分。把相邻传播段的折射率变化分别放到两端，利用 $a\bar w-\bar a w=1$ 消去余项。该式也支持中间混合介质的辅助模型。[实现](d5_colours.py)对四面逐一求和。两片分别采用扰动 $n-1$ 和 $m-1$，得到
$$
\begin{aligned}
 K&=uH-hx^2/n,& L&=h(u-x/n),\\
 R&=-B(u+1)-kz(1+z/m),&
 S&=-b(u+1)-k(1+bz)(1+z/m)/B .
\end{aligned}
$$
设 $V_i$ 是两片的阿贝数。F−C 一阶响应为 $(Z_0,U_0)=(K,L)/V_1+(R,S)/V_2$。再以各自的 $(n_d-n_C)/(n_F-n_C)$ 加权同样两项，得到 d−C 的线性化。两式是两组二元方程。两个相对部分色散很接近时，直接同时匹配两个谱向会很不稳定。实验中也保留只匹配主色差以及正则化分配的结果。

## 指定四个色散响应与两个结构量

有
$$
 K=u+xL,\quad vK-uL=u+x(v-1)/n,\quad
 F=vR-uS,\quad T=F+u+1=k(1+z/m)Q_3 ,
$$
$$
 RQ_3+u(u+1)+zF=0 .
$$
最后一式用 $BQ_3=u-z$ 消去 $B$ 即得。取未知量 $x$，令
$$
 u=K-xL,\quad d=K-x/n,\quad s=d-xL,\quad
 h=L/s,\quad H=d/s,\quad v=(s+uL)/d .
$$
给定 $A,P$，写 $p=[x(v-1)-u]/n$。由 $A(Q_3+Q_4)=u+1+kzQ_3$，
$$
 X=mA(P-p)-u-1=kzQ_3,\qquad z=X/(T-X/m).
$$
代入末个恒等式，得到
$$
 [R(u+X)+Au(u+1)](T-X/m)+(AF-R)X=0.
$$
乘以 $d^2$ 后次数至多五。若直接给定 $z,A$，则 $X=zT/(1+z/m)$，上式改用 $R(u+X)+Au(u+1)+z(AF-R)=0$，乘 $d$ 后次数至多三。若给定 $x,z$，可直接求 $Q_3=-[u(u+1)+zF]/R$。余量可由 $k=T/[Q_3(1+z/m)]$、$B=(u-z)/Q_3$、$g=(B-H)/u$ 恢复。退化分母、重根或大于取根范围的解需要另查。

## 放开两片各自的色散贡献

只保留总的 $Z_0,U_0$，用 $u,z,A,P$ 指定光路。此时同时未知两片各自的一阶贡献。以下 $T$ 采用本页定义，与 D5_QUINT 里的同名字母相差 $Q_3$。记
$$
 q=V_2/V_1,\quad Z=V_2 Z_0,\quad U=V_2 U_0,\quad
 E=1+u+Z-uU-qu,\quad \tau=z/(1+z/m),\quad r=v-1 .
$$
利用 $vK-uL$ 这个恒等式消去两个独立的色散列，得到
$$
 T=E+r(Z-qx/n),\qquad mA(P+(u-rx)/n)=u+1+\tau T .
$$
于是
$$
 D(x)r=\xi,\qquad D(x)=(q\tau-mA)x/n-\tau Z,\quad
 \xi=\tau E+u+1-mA(P+u/n).
$$
设 $C=(x-u)D+\xi x,\ K_d=uD(x-u)+\xi x^2/n,\ T_d=ED+\xi(Z-qx/n)$。在正则区 $K=K_d/C$， $T=T_d/D$， $Q_3=(u-z+\tau T)/A$。保留的方程为
$$
 (ZC-qK_d)\frac{(u-z)D+\tau T_d}{A}
 + C\big[u(u+1)D+z(T_d-(u+1)D)\big]=0.
$$
[以 $x$ 为变量的程序](d5_cubic.h)在实际浮点输入上用导数零点划分单调区间，改变符号处二分，并做原方程残差检查。乘分母引入的根不直接保留。

### 换未知数消除病态除法

当 $D$ 及 $\xi$ 都很小，先解 $x$ 再除法会使 $r$ 很不准确。也可以直接解 $r$。记
$$
 X=xr=\frac{\xi+\tau Zr}{(q\tau-mA)/n},\qquad
 T=E+Zr-qX/n,\qquad Q_3=(u-z+\tau T)/A.
$$
此处 $X$ 与上一节的 $kzQ_3$ 不同。三项都是 $r$ 的仿射函数。用 $C_r=(1+r)X-ur$，有 $K-u=X(X/n-ur)/C_r$。清分母后
$$
 [(Z-qu)Q_3+(u+1)(u-z)+zT]C_r-qQ_3X(X/n-ur)=0.
$$
这也是三次式。特别地，**轴向一阶色差取零时只剩一次方程**，因为 $X,T,Q_3$ 都成为常数。$C_r=0$ 或 $r=0$ 等退化情形未包括在该结论中。

## 指定后片内的光路后只需二次方程

给定 $u,z,B,k,Z_0,U_0$，由后片直接算 $A,Q_3,T$ 和
$$
 K=(Z+B(u+1)+kz(1+z/m))/q,\quad W=K-u,\quad a=E-T.
$$
前片有 $W=hx(u-x/n)$， $r=h(u-x)/(1+hx)$。与 $a=r(qx/n-Z)$ 联立消去厚度，
$$
 (qW-a)x^2+[naK-W(nZ+qu)]x+nWuZ=0 .
$$
在正则区，$r=a/(qx/n-Z)$， $h=-r/[(1+r)x-u]$， $g=(B-1-hx)/u$。由前片的孤立光焦度 $-u$ 先决定目录片序。这个反解允许变动 $P$，与三次式固定的条件不同。[两个反解](d5_reciprocal.h)都用四项原始响应和几何关系检验数值可靠性。

