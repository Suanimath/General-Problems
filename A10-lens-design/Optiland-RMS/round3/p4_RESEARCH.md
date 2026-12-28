# 从拉格朗日乘子到六片离散选材

本轮使用 Optiland v2.1.0 的多色 RMS 题。规则和评分曲线不变。主结果是 [f4n1](models/f4n1.optiland.json)，从旧锚点 f4c 重新选了六片中的五片，并联动曲率、厚度、光阑和空气隙。前两片也参与搜索。

## 候选和实际意义

|记录|本地原版评分|最小空气隙 mm|说明|
|---|---:|---:|---|
|[f4c](models/f4c.report.json)|0.00004550020015534608|近接触|本轮起点|
|[f4n1](runs/f4n1_verified.json)|0.00004236011078344606|约 $1.00\times10^{-9}$|当前名义最优|
|[f4gAlt](runs/f4gAlt_verified.json)|0.00004236014712993983|约 $1.00\times10^{-9}$|近似光谱替换|
|[f4nG2](runs/f4nG2_verified.json)|0.0000423685333674239|0.002|间隙增加到 2 µm|
|[f4path10](runs/f4path10_verified.json)|0.00004471763757280192|0.010|仍优于 f4c|
|[f4path20](runs/f4path20_verified.json)|0.00005524371865629089|0.020|已失去上述优势|

以五个视场的多色 RMS 的平方均值计，f4n1 较 f4c 降低约 6.90%。换算成跨场均方根，从约 0.168635 µm 降至 0.162712 µm。网页只显示十位小数。f4gAlt 与 f4n1 显示相同，采用完整反读结果保留 f4n1。


[原版报告](models/f4n1.report.json)与[独立三维复算](runs/f4n1_verified.json)相差约 $4.3\times10^{-16}$。后者另查 141 个场角、1,440 个边缘瞳方位及三条谱线，共 609,120 条光线。f4path20 在 12° 附近遇到直接牛顿瞄准收敛失败，[独立追迹器](p4_physical.py)沿瞳半径分三步求解，保留每段正向传播与截光检查。所有分数只反映名义设计，最小空气隙和通光余量都远小于普通机械公差要求。提高空气隙下限也没有自动验证加工公差。

挑战赛使用几何 RMS。固定 100 lp/mm 做补充的衍射 MTF 检查，256 网格上 [f4c](runs/mtf_f4c_100.json) 的平均值约 0.67929，[f4n1](runs/mtf_f4n1_100.json) 约 0.67466，最小值也由 0.64780 降至 0.63530。不能据此声称所有视场和成像指标都改善。

|镜片|f4c|f4n1|
|---|---|---|
|E1|LZOS Bassarab|SUMITA K-LaFK65|
|E2|NSG Pilkington-Optiwhite|NSG Pilkington-Optiwhite|
|E3|SUMITA K-GFK70|SUMITA K-LaFK65|
|E4|SUMITA K-GFK68|HIKARI E-LF6|
|E5|CDGM H-LAF54|OHARA S-LAH79|
|E6|HOYA FCD705|LZOS Bassarab|

## 同时处理曲率和离散选材

取三条谱线折射率组成 $n\in\mathbb R^{18}$，几何自由度为 $z$，有符号余量 $a\ge0$。令 $M$ 为评分，$L=M-\mu^\top a$。如果使用 µm² 的几何目标，分值、导数与乘子应一起除以 625。


在固定活动集上，$H=\nabla^2 L$ 含隐式瞄准导数与约束曲率，$A$ 为活动约束的 Jacobian。[数值代码](p4_joint.py)使用对称的 KKT 系统

$$
\begin{bmatrix}H_{zz}&-A_z^\top\\-A_z&0\end{bmatrix}
\begin{bmatrix}S_z\\S_\mu\end{bmatrix}
=
\begin{bmatrix}-H_{zn}\\A_n\end{bmatrix}.
$$

消去几何后的梯度和二阶项为 $r=M_n-A_n^\top\mu$ 和 $R=H_{nn}+H_{zn}^\top S_z-A_n^\top S_\mu$。局部的几何热启动是 $S_z\Delta n$。每次出现负乘子、未活动间隙有碰撞趋势或决定机械半径的最大足迹切换，保留该候选并在新活动集上重解。预测分数只用来筛选。临界候选必须复核实际余量、乘子和互补性。

[f4c 的 8 个活动约束](runs/p4s_schur.json)含第 5–6 面顶点间隙和第 9–10 面边缘净空。两块线性残差约为 $1.40\times10^{-12}$ 和 $3.68\times10^{-14}$，对称化前相对反对称误差约为 $9.09\times10^{-14}$。记录中还包括步长折半、全空间一致性与尺度恒等式检查。另见[重优化有限差分](runs/p4s_slope_checked.json)。f4c 的固定材料接触分支余量很小，直接沿原分支收敛不能弥补目标差距。


### 为什么有四个负特征值仍很难换料

设 $G$ 为真实目录，$K=\operatorname{conv}(G)^6$。对 1,501 条不同光谱，在原始折射率坐标求凸包与欧氏信赖域。在 f4c 上 $R$ 有四个负特征值，约为 $-5.37425,-1.12339,-0.00049739,-0.00015853$。本轮不再只试单根特征向量。

[有理数核验](runs/p4n_polar.json)保存了活动面和正系数组合。它限定在目录和四根**已存储向量**的二进制有理表示上。若 $U$ 是四列向量组成的矩阵，$D$ 是活动材料面的可行侧法向，则每个正负坐标向量都属于 $(DU)^\top$ 的非负列锥。因而 $DUy\ge0$ 蕴含 $y=0$。不能把这个结论直接外推到任意浮点近似或完整 18 维空间。

[全空间切锥](runs/p4n_cone.json)则有一阶下降，临界锥上得到约 $-1.48268$ 的数值 Rayleigh 商。考虑正曲率方向的代价后，最小化

$$
r^\top \delta+\frac{1}{2}\delta^\top R\delta,\quad n+\delta\in K,\quad \|\delta\|_2\le\rho .
$$

按预测与实际比值更新半径并重建 KKT 系统。在半径 $3\times10^{-6}$ 附近，预测分数变化约 $-6.64\times10^{-12}$，实际连续重优化约 $-6.67\times10^{-12}$。这一结果支持连续模型的一阶预测，尚需解决目录离散性。


### 材料回代

将 $n$ 用可逆的线性变换 $v=Bn$ 表示，三个坐标分别为 $-8n_d$、$80(n_F-n_C)$、$675n_F-2250n_d+1575n_C$。这种变换与取凸包可交换。旧的非线性 $h$ 坐标不满足此性质。例子 q4hu62 在原始空间有四片越界，原始凸包修正后 RMS 从 0.14231 增至约 0.14444 µm。这两项都是连续目标。

[p4Run](runs/p4Run.json)接受 12 个重锚定步骤后继续[p4Long](runs/p4Long.json)，第 15 步 RMS 为 0.14184356 µm，实际与预测降幅之比 0.9813。取该步为离散回代起点。对任一片的目录点 $v_i$，令

$$
P(v)=\min_{p\ge0,\ \sum p_i=1,\ \sum p_i v_i=v}
\sum_i p_i\|D(v_i-v)\|^2
=\operatorname{conv}_{\rm low}\{\|D v_i\|^2\}(v)-\|D v\|^2.
$$

$D$ 满秩时 $P$ 非负，且仅在真实光谱上为零。[实现](p4_variance.py)构造四维下凸包支持面，在线性化负二次项后用约束生成求解，同时重追决定是否接受。对六片均开放，$D=\operatorname{diag}(0.35,0.65,1.6)$，逐渐增加惩罚。将选中的真实材料用高精度 KKT 求解到 [f4n1](runs/f4n1_kkt.json)。新处方有七个[活动约束](runs/p4n1_schur.json)，原处方的切锥证据不可直接移植过来。


## 对照实验的边界

单换料、双换料、活跃集切换和全局组合的比较口径不同。

* 在 f4c 周围筛查 9,000 个单换和 33,750,000 个双换候选，重算活动约束与足迹分支。本轮没有从这些局部替换得到新纪录。对[同一个 700 组候选池](runs/p4paired_match.json)，每条路线给每个起点 59 次含 Jacobian 的实际求值和 63 次函数求值，均回到 0.16863459 µm 左右。这个预算对照不涵盖后来的长程连续路径。
* 对 27 个实际或连续处方，各拟合四个包含片间耦合的光学二次模型。三组离散条件抽样后保留 4,449 个真实组合。按相同配额比较[联合热启动](runs/p4gjoint_GPU.json)和[只继承几何](runs/p4gcontrol_GPU.json)。两边都选回 f4n1，第二名的高精度重算为 f4gAlt。
* 目前是同一原版评分标准下的设计对比。公开排行榜没有披露各自总算力，不据此声称同预算优于参赛者。CPU 求解小型 KKT、精化和原版反读，GPU 执行 FP64 离散枚举和批量实际光线。独立复核沿用相同提交文件和像距。温控等待时间不当成算法收益。

## 六片联合的离散分布

[联合选材](p4_markov.py)保留真实六片组合 $a$ 的概率分布，不仅保留各片的均值。令 $K$ 为真实瞄准的光学 Jacobian、近活动约束和信赖域正则化组成的正规矩阵在几何维度的 Schur 补。为避免直接作两个大数的差，实际实现对增广 Jacobian 作 QR 分解。


用先前的 $D$ 重标度、取正的谱幂，再把得到的正定矩阵的逆记作 $\Sigma$。这里的高斯模型是局部灵敏度的近似，不假设实际玻璃服从高斯分布。每个结点对应一片光谱三维向量，边的权为

$$
I_{ij}=\tfrac12\log\frac{\det\Sigma_{ii}\det\Sigma_{jj}}{\det\Sigma_{\{i,j\},\{i,j\}}}.
$$

取最大权生成树 $T$，由二元边缘和一元边缘相除得到树上精度矩阵

$$
Q_T=\sum_{ij\in T}[\Sigma_{\{i,j\},\{i,j\}}^{-1}]
-\sum_i (\deg_i-1)[\Sigma_{ii}^{-1}].
$$

方括号代表将区块嵌回 18 维。树分布等价于根结点的密度乘以每条边的高斯条件密度。因此它正定，并保留每条树边的二元边缘。这些性质在加入对角混合项之前检查。

对混合均值 $x$ 使用 $\beta\mathbb E\|a-x\|_Q^2$ 惩罚。固定中心并线性化光学后，给定 18 个等式乘子 $\nu$，新列的检验数只含点项和边项

$$
\min_{a\in G^6} \ \beta(a-x)^\top Q(a-x)+\nu^\top(a-x)+\nu_0 .
$$

[GPU 动态规划](p4_forest.cu)沿树边做双向最小加法递推，计算全部条件最小值，时间为 $O(10|G|^2)$，不枚举 $|G|^6$。对树代理的离散最小值是精确的，不能将它当作真实光学目标的全局最优值。五次每片六个状态的小目录穷举以及三次 CPU 与 GPU 的全目录比较，[最大绝对误差](runs/p4Forest_verify.json)为 $6.66\times10^{-16}$。


[同额实光线试验](runs/p4LeadLa_replay.json)以 p4Long 的第 3 个点为共同起点。每次用 QR 将权重压缩到至多 20 个组合，保留总质量、18 个均值和二次矩。候选生成用 14 个惩罚系数，每档最多 12 步。在下面的 GPU 实验中，保留的真实玻璃组合数逐轮固定为 235、110、55、20，分别分配 34、32、37、24 步。四种模型共覆盖 687 个不同组合。

|方差模型|提议阶段列定价次数|末轮 20 项中小于 0.165 µm|末轮中位数 µm|
|---|---:|---:|---:|
|[最大信息树](runs/p4MkLm_forest.json)|524|3|0.17863|
|[保留对角块](runs/p4MkLi_forest.json)|487|4|0.17513|
|[原有坐标权重](runs/p4MkLb_forest.json)|583|2|0.17970|
|[按片序连接](runs/p4MkLd_forest.json)|551|4|0.17874|

首轮各有 0、1、0、2 项被追迹器拒绝，已占用配额。末轮的数值是筛选代理。四组都以 f4n1 的材料胜出，第二名是 f4gAlt。这个锚点上，更复杂的最大信息树没有表现出稳定优势。首次回放在第一阶段完成后因写入日志时缺少 os 导入中断，已修正后从首阶段重跑。表内取完整重跑记录，未把失败批次的资源消耗混入各组名义比较。


## 复现入口

在本目录按 [REPRODUCE.md](REPRODUCE.md) 准备原版外部评测器与基础 C++ 库。另需 Clarabel 0.11.1。已有数字来自 Linux x86-64、Python 3.12 与 NVIDIA RTX PRO 4500。CPU 和 CUDA 运行环境可分开安装。检查已有处方时只执行独立验证。重建阶段在副本中运行，生成新处方应选择未用过的输出名。

~~~bash
export SLOT=11 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python f4_verify.py f4n1
python ../../Optiland-Results/s4_judge.py rms f4n1
python -c 'import f4_kkt,q4_cpu; f4_kkt.build(); q4_cpu.build()'
python p4_joint.py build
python p4_joint.py raw f4c p4sch
python p4_joint.py schur p4sch p4s
python p4_joint.py slopes p4s all
python p4_cone.py cone p4s p4n
python p4_witness.py p4n
python p4_cone.py run p4s p4n 210
python p4_cruise.py path p4Run 12 .0001 .02 p4s
python p4_cruise.py path p4Long 16 .034 .085 p4Runa11
python p4_variance.py run p4Long:2 p4vaNext 0 secondary
python p4_final.py p4vaNext f4Repeat 0
python submit_local.py models/f4Repeat
python f4_verify.py f4Repeat
~~~

联动选材的辅助实验按以下参数复算。须在本机有空闲显卡和可用硬件传感器时执行。资源监控用同级双片目录的 guard.py，指定的 CPU 核必须在允许的亲和集合内。

~~~bash
export DEVICE_RMS=gpu RMS_DUTY=.30 SLOT=11
guard=../../Optiland-Doublet/guard.py
python "$guard" dpTest p4_forest.py p4Forest
python "$guard" treeRun p4_markov.py p4Long:2 p4MkLm mi .65 .11 14 12 1 7 21

python "$guard" treeDiag p4_markov.py p4Long:2 p4MkLi independent .65 .11 14 12 1 7 21
python "$guard" treeBase p4_markov.py p4Long:2 p4MkLb base .65 .11 14 12 1 7 21
python "$guard" treePath p4_markov.py p4Long:2 p4MkLd path .65 .11 14 12 1 7 21
python "$guard" pairedList p4_mkreplay.py prepare p4MkLm,p4MkLi,p4MkLb,p4MkLd p4CapL 235
python "$guard" pairedRays p4_mkreplay.py replay p4CapL p4LeadLa joint 55 20 standard
~~~

## 第二个连续锚点的回放

p4nAfter 的索引 19 候选在连续松弛下约为 0.119315 µm。按[同额回放记录](runs/p4LeadN_replay.json)，四组各取 245 个物理种子，合并去重后共 793 个。tree、diag、base、path 的最佳筛选 RMS 分别约为 0.17405833、0.18214029、0.17874679、0.17405833 µm。四组均未胜过 f4n1。此处比较的是离散回代后的筛选值，不能把松弛解的数值计入正式成绩。
