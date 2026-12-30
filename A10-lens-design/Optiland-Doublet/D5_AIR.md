# 从中间空气层反解消色差双片

## 范围与成绩

用负前片和正后片之间的空气作为参考，得到三种可直接换料的反解。代数推导也允许相反片序。对整机的实光线，采用瞳面面积加权、三色共用质心和一个平面探测器。搜索阶段没有更改原评分器。当前参考为 [N-KZFS11 与 K-GFK68](models/d5_bestApex.report.json)，本机 v2.1.0 评为 0.004300572892958893。

|方法|保持的量|规则分数或筛选结果|
|---|---|---:|
|按折射率微分的一次反解|一条近轴入射关系、空气层映射、两项导数|[试算](runs/d5_airAFit.json) 0.00479852|
|保留 F、d、C 三色的二次反解|空气层映射与三色各两项|[原版](models/d5_bestSixAll.report.json) 0.004343005481469567|
|尺寸反解|四项形状与两个三色差值|[小样本原版](models/d5_bestSize.report.json) 0.004436533212329989|

三行的材料数量和预筛预算不同，表格描述已经找到的设计。**目前没有超越参考设计**。积分误差、焦距留量、近轴条件和实际成像要分别核对。

## 用空气直线匹配两个界面的方向变化

沿用 [逐面折射记号](D5_IMPULSE.md)，长度以 d 线焦距为单位，四个面从 1 编到 4。空气间隔为 $g$。考虑其中一条单位方向为 $V$ 的真实直线。第二面到第三面的两条法向 $N_i=e_z-c_i Y_i$ 取以各自顶点为原点的交点 $Y_i$。写
$$
P=I-VV^\top,\quad a=P N_2,\quad b=P e_z,\quad
\lambda=c_3/c_2,\quad G=g c_2,\quad \delta=1-\lambda+\lambda G .
$$
因为 $Y_3=Y_2+\ell V-g e_z$，故 $P N_3=\lambda a+\delta b$。这在子午面、任意真实斜光线以及两面共形时都成立。式中没有近轴近似。当前坐标要求 $c_2\ne0$。

某一实际波长的前后片折射率为 $N,M$，从空气直线恢复玻璃中两个单位方向 $V_N,V_M$。切向光学动量连续且穿过前向球冠，得到
$$
f_j(s)=\sqrt{1-s/j^2}-\frac{\sqrt{1-s}}{j},\qquad
P(V_M-V_N)=f_M(|a_3|^2)a_3-f_N(|a|^2)a,\quad a_3=\lambda a+\delta b.
$$
改变材料时，可保留这条空气直线坐标上的偏折。把目标向量加上新前片的 $f_{N'}(|a|^2)a$，写成 $Y=X_a a+X_b b$。令 $y^2=Y^\top Y$。在 $y^2<1,M'\sqrt{1-y^2}>1$ 下，利用 $|M'V_{M'}-V|$ 得到
$$
\binom{\lambda'}{\delta'}=\frac{M'}{\sqrt{M'^2+1-2M'\sqrt{1-y^2}}}\binom{X_a}{X_b}.
$$
若 $a,b$ 独立，上式给出唯一解。若共线，则使用原系数逐项分配，保留一个特定解。基于入射坐标的匹配不能保证更换玻璃后同一入瞳点仍沿同一条空气直线传播。因此每份物理候选都要重新追迹。[三维实现](d5_airbend.py)在原材料记录和随机取出的 20,000 对现实光谱上交叉核对。八组条件的系数最大误差小于 $4\times10^{-16}$。通过宽松几何检验的数量从近轴方案的 1,492 对到外缘取样的 2,815 对，见[结果](runs/d5_airmatch.json)。

## 一次反解

以下 $n,m$ 为 d 线折射率，$s=n-1,\ t=m-1$。用 $K,L$ 表示第二面前的有符号近轴入射量在单位高度、单位动量两列中的系数。相对入瞳前顶点，$h=t_1/n,\ k=t_2/m$ 是约化厚度。平行光线在前三个折射面后动量为 $x,u,z$，在第三、第四面高度为 $B,A$，单位动量光线在第三面高度为 $b$、折射前后动量为 $v,v_3$。有
$$
v=(1+sL)/n,\qquad x=nu-sK,\qquad C=c_2=vK-Lu,\qquad
h=(v-1)/(s C),\quad g=G/C,\quad c_3=\lambda C.
$$
记 $\ell=(v-1)K/n$，$a=1-t\lambda(G-1)$，$d=-t\lambda K$，$\eta=t\lambda(1+sG)-s$。代入第三面矩阵有
$$
B=[K+(G-1)u]/C,\quad b=[(v-1)/s+Gv]/C,\quad
z=au+d,\quad v_3=v-t\lambda C b,\quad v_3 x-z=\eta C .
$$
最后两式使材料响应方程中的二次项消失。令 $q=V_2/V_1$ 为阿贝数之比，目标 $Z,U$ 为沿 F 减 C 折射率方向，在固定 d 线高斯像面上对两列位置的导数，并已乘后片阿贝数。由[光谱导数](D5_COLOURS.md)有
$$
Z=q(u+x\ell/C)-B(1+u)-zT_0,\quad
U=q\ell/C-b(1+u)-v_3 T_0,\qquad T_0=k(1+z/m).
$$
取 $v_3 Z-z U$，用 $v_3 B-z b=1$ 和 $v_3 x-z=\eta C$，直接得到
$$
\boxed{(qv_3-1+aU)u=1+v_3Z-dU-q\ell\eta.}
$$
得到 $u$ 后代回上面两式以求 $T_0$。再求 $A=B+kz,\ c_1=-x/s,\ c_4=-(1+z)/(t A)$。一次方程退化或后片 $m+z=0$ 要换参数。到这里用的只有折射率一阶微分。

[反解](d5_airchart.py)独立用有理数的前向导数检查 2,000 例，并用复步长对 20,001 份含近重复记录的存档交叉核验，最大归一化几何差 $5.39\times10^{-11}$，见[数值记录](runs/d5_airinv.json)。[初筛](runs/d5_airA.json)及[相同优化阶段](runs/d5_airAFit.json)在两组参考、每组 19,600 对玻璃上没有超过原处方。该结果用 CPU，实际函数调用量按迭代接受情况分别记录。

## 不截断色散的六行反解

d 线焦距取 1，第三面到高斯像面仍用真实的后片传播和第四面折射。记 $\kappa_\lambda=(M-m)/[M(m-1)]$，$q_\lambda=(M-1)/(m-1)$，$\xi=N-1$。暂时把所有横向高度乘 $C$，动量不变。于是在第二面折射前到第三面折射后的矩阵为
$$
\begin{pmatrix} a&G\\ e&d\end{pmatrix}
=\begin{pmatrix}1&0\\-(M-1)\lambda&1\end{pmatrix}
\begin{pmatrix}1&G\\0&1\end{pmatrix}
\begin{pmatrix}1&0\\\xi&1\end{pmatrix},\qquad
a=1+G\xi,\quad d=1-(M-1)\lambda G,\quad e=\xi-(M-1)\lambda a.
$$
这里 $a,e,d$ 只表示这条谱线的矩阵元素。引入 $D=C B,\ T=C k(m+z)$。从第三面折射后到 d 线像面，缩放坐标的第一行是
$$
\alpha=1-q_\lambda(1+z),\quad
\omega=C A+\alpha C k m/M=D-\kappa_\lambda T.
$$
第二个等号利用 $A=B+kz$。这使得后片厚度和内部动量的乘积可作为一个变量保留。令
$$
R=a\alpha+e\omega,\quad S=G\alpha+d\omega.
$$
三色分别规定像面第一行 $(O_\lambda,I_\lambda)$，单位是未乘 $C$ 的高度和动量。在 d 线上按定义必须为 $(0,1)$。暂记 $p=c_1,\ H=Ct_1,\ J=Hp$。将前片第一面和第一段传播乘回去，
$$
\boxed{R=O_\lambda+\xi p I_\lambda,\qquad S=I_\lambda C-O_\lambda H/N-\xi I_\lambda J/N.}
$$
这六个方程对 $(z,D,T,C,H,J,p)$ 全部线性。只剩一个闭合条件 $J=pH$。分别把三条 $R$ 方程和三条 $S$ 方程列成矩阵
$$
M_1=[-q_\lambda a,\ e,\ -\kappa_\lambda e],\qquad
M_2=[I_\lambda,\ -O_\lambda/N,\ -\xi I_\lambda/N].
$$
当两矩阵可逆，先解得 $(z,D,T)$ 关于 $p$ 的仿射式，再解 $(C,H,J)$ 关于 $p$ 的仿射式。最后只求
$$
H_1p^2+(H_0-J_1)p-J_0=0.
$$
若此式不恒等为零，正则解至多两个。若已经有一个有理数根，且 $H_1\ne0$，另一个根也是有理数。用两根和求出另一根，再作用一次即可回到原解。它们的全孔径成像没有相等的理由。矩阵奇异、$C=0$、$m+z=0$、$A=0$ 与无效球冠均需另外处理。

**逆命题检验**　令恢复的前面三个折射面到第三面折射后的实际 d 线矩阵为 $M_d$。它在缩放基下的行列式为 1，第一列记作 $(D_*/C,z_*/C)^\top$。由 $O_d=0,I_d=1$ 可知 $(-z,D)M_d=(0,C)$。右乘 $M_d^{-1}$ 得 $(-z,D)=(-z_*,D_*)$，所以反解的 $D,z$ 与实际几何一致。恢复公式为
$$
t_1=H/C,\quad g=G/C,\quad k=T/[C(m+z)],\quad
c_3=\lambda C,\quad A=D/C+kz,\qquad c_4=-(1+z)/[(m-1)A].
$$

[数值反解](d5_sixrow.py)用 22,001 份存档测试，两个根中最接近原处方者的归一化误差中位数约 $2.34\times10^{-12}$，最大值约 $9.73\times10^{-7}$。在矩阵病态时不宜仅凭浮点判据宣布无解。[记录](runs/d5_sixrow.json)中有 1,448 个备选根通过初筛。每个合法光阑类别先将两个根分别试追，按同一材料、同一光阑和相同迭代上限成对重优。最终 578 对中，第二支有 12 个显著胜例、39 个负例，阈值为 $10^{-8}$。两组最好均约 0.006761963，见[对照](runs/d5_sixpair.json)。两组实测调用次数不同。

[目录试验](runs/d5_sixAll.json)对每组输入检索全部 1,125,749 对替代光谱。四种空气层设定分别从当前最佳和一个连续材料参考提取数值，后者仅供生成目标。真实光线通过后才进入[局部优化](runs/d5_sixAllFit.json)。最后获得的 [FCD505 处方](models/d5_bestSixAll.optiland.json)在 16×64 和 32×128 独立积分分别为 0.004343005481471074、0.004343005481463449。[反读核对](runs/d5_bestSixAll_checked.json)与之前同一玻璃家族只差极少量。未发现超过现有本地最佳的设计。


## 尺寸与形状分离

另外固定 $\rho=c_1/C,H=Ct_1,\lambda,G$，允许尺度 $C$ 和后片参数 $T$ 自由。设
$$
b=G+aH/N,\quad v=d+eH/N,\quad
B_\lambda=a-b\xi\rho,\quad Z_\lambda=e-v\xi\rho.
$$
d 线的两量为 $B$ 和 $Z$，所以 $z=CZ$。在这个坐标下所有有限波长在 d 线近轴像面上的两项响应分别为
$$
\begin{aligned}
O_\lambda&=(1-q_\lambda)B_\lambda
 +C(B Z_\lambda-q_\lambda Z B_\lambda)-T\kappa_\lambda Z_\lambda,\\
C I_\lambda&=(1-q_\lambda)b
 +C(B v-q_\lambda Z b)-T\kappa_\lambda v .
\end{aligned}
$$
两侧均对 $(C,T)$ 仿射。给定两项谱线差值，例如 $O_F-O_C$、$I_F-I_C$，第二式的目标乘 $C$ 移到左边，解二元一次方程即可。两行也能分别采用不同的谱线组合。这个表达式保留整组三色近轴转移，不做导数近似。

[有理数测试](d5_airrational.py)使用独立的前向矩阵和精确有理数消元，1,600 个算例中两个根均恢复相同的三色目标，尺寸反解也全数还原，覆盖 236 个首面为平面、400 个气隙为零、275 个两内面等曲率的代数样本。这些类别有重叠，未要求完整物理可行。[结果](runs/d5_airrational.json)以及 [24,001 份浮点数据](runs/d5_hominv.json)可供复核。

[初步筛选](runs/d5_sizeA.json)取两组输入，各 24,576 对材料、11 种规则。每组保留 56 个起点，[再优化](runs/d5_sizeAFit.json)得到 N-KZFS11 与 E-PSKH1。[独立复算](runs/d5_bestSize_checked.json)的两个网格分数分别为 0.004436533212339267 和 0.004436533212332437。额外用[虚拟中间材料的输出](runs/d5_sizeShell.json)作目标，只有第一组的固定光焦度规则提供可追迹试算，最优[剩余约束仍为负](runs/d5_sizeShellFit.json)，没有把它列为成绩。


## 全目录回放

[GPUQ 59](runs/d5_sizeGPU.json)从两个目标、每目标八种尺度与形状的恢复策略出发。在选定片序中每组处理 1,125,749 对真实材料，排除本地最佳配对。[16 组等预算光线优化](runs/d5_sizeGPUEqual.json)各取 104 份处方，每份三段 858 次候选评估，单组 89,232 次，合计 1,427,712 次。提案及验收另计。各组采用同一 RTX PRO 4500 与 FP64。最佳搜索代价 0.00434300570543，来自按内表面光焦度转移的策略，仍是 SCHOTT N-KZFS11 和 HOYA FCD505。未将另一轮同一玻璃组合的原版分数冒作本轮验收。

