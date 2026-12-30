# 固定四个形状比时，如何沿 F 与 C 焦差带搜索

第三题的独立选材试验，不改变消色差双片的共同像面和实际评分。

令四面曲率为 $c_1,\ldots,c_4$，前后片厚度为 $t_1,t_2$，气隙为 $g$，两玻璃的折射率为 $n_\lambda,m_\lambda$，d 线焦距为 $f$。在 $c_2\ne0$ 的片区取
$$
(\rho,H,\ell,W)=(c_1/c_2,t_1 c_2,c_3/c_2,g c_2),\qquad C=f c_2,\quad v=t_2c_2/m_d.
$$
本节大写 $C$ 是尺度，色线以下标区分。对单位高度平行入射，定义
$$
 x=-(n-1)\rho,\quad h=1+Hx/n,\quad U=x+(n-1)h,\quad
 B=h+WU,\qquad Z=U-(m-1)\ell B .
$$
以上各量独立对每一波长计算。记 $T_\lambda=Z_\lambda m_d/m_\lambda,\ r_\lambda=(m_\lambda-1)/(m_d-1)$。末面高度及消去 d 线光焦度后的系统焦度乘以 $f$ 分别为
$$
 A_\lambda=B_\lambda+vT_\lambda,\qquad
 P_\lambda=(1+CZ_d)r_\lambda A_\lambda/A_d-CZ_\lambda .
$$
这保证 $P_d=1$。沿 $C$ 方向固定 $v$，$P_\lambda$ 为一次函数。沿 $v$ 固定 $C$，$A_d P_\lambda$ 为一次函数。因此
$$
 |\Delta f_{FC}-o|\le w,\qquad
 \Delta f_{FC}=f\,(A_F/P_F-A_C/P_C)
$$
可按两端点方程的实根切分。每次直接代回原有理式并避开极点。[构造与核对](d5_strips.py)和[定向条件优化](d5_stripopt.py)保留边界和驻点。1,500 个样本分别做两轴、有无焦差限制的[交叉检查](runs/d5_stripLine.json)，未发现测试网格有可行值而选根器无解，也未发现网格值更优。抽样结果不能替代全域证明。

### 按倒数焦距差反解尺度

若固定的是 $P_F/A_F-P_C/A_C=\delta$，令 $d_\lambda=r_\lambda Z_d A_\lambda-Z_\lambda A_d$。当分母非零时
$$
 C=\frac{(\delta A_d-r_F+r_C)A_FA_C}{d_F A_C-d_C A_F}.
$$
这样只需沿 $v$ 的一条有理曲线搜索。[核对程序](d5_vergence.py)及[数值结果](runs/d5_vergA.json)显示，在参考形状、固定 $v=1.24128722$ 时，1,125,750 个有序代表对中有 1,106,254 个通过异号及非零判据。在各自的 $0\le v\le v_\max$ 整段通过该判据的有 767,174 个。判据是浮点筛选，固定形状，不能据此删除其余玻璃。等价倒数焦距差只是一项近轴条件。

### 在真实目录上的结果

[初选](runs/d5_stripA.json)在 d5_bestApex 与 mix2 两个起点各运行 14 组。每组筛 14,000 个样本，已有配对按脚本的排除集跳过。固定形状且按 C、v、C 顺序重解、把焦差限在参考值 ±0.005 mm 的分支在 mix2 上最好。[连续优化记录](runs/d5_stripEqual.json)每组 40 个起点，FP64 单线程，每起点 858 次函数计算。3×4、5×6、7×9 均为半瞳网格。28 组合计 960,960 次，所有生成成本另列，不能声称端到端等时。该起点上的固定基线与最佳分支在这一阶段分别是 0.00611112、0.00468819。两者是筛选指标。

[锁定处方](models/d5_bestStrip.optiland.json)采用 OHARA BAH54 与 SUMITA K-GFK68。[原版重读](runs/d5_bestStrip_checked.json)为 **0.00468818665203103**。独立 16×64 和 32×128 分别为 0.00468818665205086 和 0.00468818665204436，仍比 d5_bestApex 高约 9.0%。本路线未产生新纪录。
