# 广角 MTF 的玻璃、结构与通光量联合设计

本表只列出通过本机冻结 v2.1.0 评分器并独立复核的处方，均未由本分支上传。20 lp/mm 的四场损失越小越好。降幅采用开始比较时的公开参考值 0.0038578179，不代表实时榜单名次。

若要求最低瞳平均体透射率达到 65%，宜先看 x4pulse。若同样要求较大的通光余量和误差盒内的机械及近轴可行性，可看 x4canopy。x4fern 用额外的绿色吸收换得两网格均低于 0.00295，同时最低平均体透射率降到 46.10%。[合格处方汇总](runs/x4_spherical_confirmations.csv)和[暂停时的恢复清单](x4_resume.md)分别记录实测值与尚未完成的实验。

| 处方下载 | 本地分数 | 512 网格独立重算 | 较参考值降低 | 最低瞳平均体透射率 | 无镀膜单程近似 | 名义最小间隔，µm |
|---|---:|---:|---:|---:|---:|---:|
| [胶合灰绿 x4fern](models/x4fern.optiland.json) | [0.002940457997476186](models/x4fern.report.json) | [0.002949884924](runs/x4fern_512.json) | 23.78% | [46.10%](runs/x4fern_iso_256.json) | [15.18%](runs/x4fern_fresnel.json) | [18.97](runs/x4fern_audit.json) |
| [胶合单灰加 Rubin-clear x4sunbeam](models/x4sunbeam.optiland.json) | [0.0029501494433475522](models/x4sunbeam.report.json) | [0.002959612179](runs/x4sunbeam_512.json) | 23.53% | [61.59%](runs/x4sunbeam_iso_256.json) | [20.27%](runs/x4sunbeam_fresnel.json) | [18.75](runs/x4sunbeam_audit.json) |
| [胶合单灰 x4pulse](models/x4pulse.optiland.json) | [0.002951132048366679](models/x4pulse.report.json) | [0.002960607895](runs/x4pulse_512.json) | 23.50% | [66.15%](runs/x4pulse_iso_256.json) | [21.26%](runs/x4pulse_fresnel.json) | [24.48](runs/x4pulse_audit.json) |
| [胶合单灰 x4laser](models/x4laser.optiland.json) | [0.002973221885828649](models/x4laser.report.json) | [0.002982571183](runs/x4laser_512.json) | 22.93% | [65.85%](runs/x4laser_iso_256.json) | [17.61%](runs/x4laser_fresnel.json) | [0.31](runs/x4laser_audit.json) |
| [胶合单灰 x4neon](models/x4neon.optiland.json) | [0.002977351328883108](models/x4neon.report.json) | [0.002986714715](runs/x4neon_512.json) | 22.82% | [65.98%](runs/x4neon_iso_256.json) | [17.64%](runs/x4neon_fresnel.json) | [11.57](runs/x4neon_audit.json) |
| [胶合单灰 x4silver](models/x4silver.optiland.json) | [0.0029887264113905845](models/x4silver.report.json) | [0.002998153001](runs/x4silver_512.json) | 22.53% | [66.13%](runs/x4silver_iso_256.json) | [18.07%](runs/x4silver_fresnel.json) | [46.50](runs/x4silver_audit.json) |
| [有界扰动复核的胶合单灰 x4canopy](models/x4canopy.optiland.json) | [0.002993793303435739](models/x4canopy.report.json) | [0.003003392063](runs/x4canopy_512.json) | 22.40% | [66.17%](runs/x4canopy_iso_256.json) | [21.24%](runs/x4canopy_fresnel.json) | [25.50](runs/x4canopy_audit.json) |
| [胶合单灰 x4solar](models/x4solar.optiland.json) | [0.0029982115980191014](models/x4solar.report.json) | [0.003007678508](runs/x4solar_512.json) | 22.28% | [66.14%](runs/x4solar_iso_256.json) | [18.78%](runs/x4solar_fresnel.json) | [51.27](runs/x4solar_audit.json) |
| [胶合单灰 x4zircon](models/x4zircon.optiland.json) | [0.003010412757247515](models/x4zircon.report.json) | [0.003019883327](runs/x4zircon_512.json) | 21.97% | [66.01%](runs/x4zircon_iso_256.json) | [18.91%](runs/x4zircon_fresnel.json) | [48.12](runs/x4zircon_audit.json) |
| [胶合单灰 x4lumen](models/x4lumen.optiland.json) | [0.0030298162400633375](models/x4lumen.report.json) | [0.003039224386](runs/x4lumen_512.json) | 21.46% | [65.41%](runs/x4lumen_iso_256.json) | [18.82%](runs/x4lumen_fresnel.json) | [0.32](runs/x4lumen_audit.json) |
| [放大余量的胶合单灰 x4haven](models/x4haven.optiland.json) | [0.0030459637832198827](models/x4haven.report.json) | [0.003055709317](runs/x4haven_512.json) | 21.04% | [66.58%](runs/x4haven_iso_256.json) | [18.95%](runs/x4haven_fresnel.json) | [44.14](runs/x4haven_audit.json) |
| [胶合双灰 x4delta](models/x4delta.optiland.json) | [0.0030556467606201263](models/x4delta.report.json) | [0.003065142807](runs/x4delta_512.json) | 20.79% | [32.80%](runs/x4delta_iso_256.json) | [9.46%](runs/x4delta_fresnel.json) | [0.30](runs/x4delta_audit.json) |
| [放大余量的胶合单灰 x4prism](models/x4prism.optiland.json) | [0.0030723296470197056](models/x4prism.report.json) | [0.003082013853](runs/x4prism_512.json) | 20.36% | [65.85%](runs/x4prism_iso_256.json) | [18.99%](runs/x4prism_fresnel.json) | [31.58](runs/x4prism_audit.json) |
| [提高抗扰余量的胶合单灰 x4haven2](models/x4haven2.optiland.json) | [0.0030755089867998435](models/x4haven2.report.json) | [0.003085295613](runs/x4haven2_512.json) | 20.28% | [66.45%](runs/x4haven2_iso_256.json) | [17.81%](runs/x4haven2_fresnel.json) | [36.18](runs/x4haven2_audit.json) |
| [放大余量的胶合单灰 x4brook](models/x4brook.optiland.json) | [0.0031224884418775225](models/x4brook.report.json) | [0.003132356540](runs/x4brook_512.json) | 19.06% | [61.20%](runs/x4brook_iso_256.json) | [17.49%](runs/x4brook_fresnel.json) | [30.00](runs/x4brook_audit.json) |
| [分立单灰 x4horizon](models/x4horizon.optiland.json) | [0.0033949830901638537](models/x4horizon.report.json) | [0.003406386152](runs/x4horizon_512.json) | 12.00% | [67.57%](runs/x4horizon_iso_256.json) | [15.12%](runs/x4horizon_fresnel.json) | [0.30](runs/x4horizon_audit.json) |
| [分立双灰 x4nova](models/x4nova.optiland.json) | [0.0034046369909695572](models/x4nova.report.json) | [0.003415841780](runs/x4nova_512.json) | 11.75% | [36.37%](runs/x4nova_iso_256.json) | [8.95%](runs/x4nova_fresnel.json) | [0.30](runs/x4nova_audit.json) |
| [分立单灰 x4aurora](models/x4aurora.optiland.json) | [0.003416943200513691](models/x4aurora.report.json) | [0.003428430365](runs/x4aurora_512.json) | 11.43% | [67.09%](runs/x4aurora_iso_256.json) | [15.19%](runs/x4aurora_fresnel.json) | [0.30](runs/x4aurora_audit.json) |
| [放大余量的分立单灰 x4robust](models/x4robust.optiland.json) | [0.0036258666947211753](models/x4robust.report.json) | [0.003638057381](runs/x4robust_512.json) | 6.01% | [67.01%](runs/x4robust_iso_256.json) | [15.48%](runs/x4robust_fresnel.json) | [30.03](runs/x4robust_audit.json) |

“单灰”和“双灰”分别表示第 3 片或第 3、8 片使用目录内的 Rubin-grey 玻璃。“灰绿”另在第 8 片使用 Rubin-green，分列以说明其额外色偏和光量代价。最低瞳平均体透射率为 4 视场 × 3 波长中的最小平均功率透射率，仅计玻璃体吸收。无镀膜列还以独立界面的标量近似计入菲涅耳反射，未计传感器、杂散光、多次反射和层间干涉。该独立估计不参与比赛评分。

本轮主要结构改动是把第三、四片之间的两张球面合并为真实胶合面，在该面上设置唯一圆形光阑。[x4delta 的反向重算](runs/x4delta_glassq.json)显示，30° 蓝光约有 17.42% 的瞳面积使用了相同界面法向下空气层无法传播的光线。[61 个视场的全瞳检查](runs/x4delta_angles_61.json)还显示，20 lp/mm 的最小多色 MTF 为 0.92737。

## 为什么选择第 3 片

固定视场、波长和方向，用 p 标记瞳面样本，r 为整数平移量，q = p + r。对于第 j 片玻璃，设光线在内部的几何路程为 L_j(p)，功率衰减系数为 α_j。Beer 定律给出复光瞳的模及分母

$$
A_p = \exp\!\left[-\tfrac12\sum_j\alpha_j L_j(p)\right],
\qquad E=\sum_p A_p^2 .
$$

每个方向的频移用对应的像方边缘光线实际方向余弦跨度标定。设 Δu 是该跨度，N 是瞳面网格边长，λ 以 mm 为单位，ν=20 mm⁻¹。实数平移量为 (N−1)νλ/|Δu|，按其小数部分线性组合相邻两个整数平移。将相位差、横向色差的主光线偏移、平移插值系数及 1/3 颜色权重合并为 c_pq。只取两端均落在圆瞳内的像素对。相同场与方向内，复传递量和某一波长对吸收系数的导数为

$$
Z=\sum_{\lambda,r,p} c_{pq}\frac{A_pA_q}{E},
\qquad
\partial_{\alpha_{j,\lambda}}Z
=\sum_{r,p} c_{pq}\frac{A_pA_q}{E}
\left(\frac{\sum_s L_j(s)A_s^2}{E}
-\frac{L_j(p)+L_j(q)}{2}\right).
$$

因此在单色光瞳上均匀衰减不会提高归一化 MTF。负透镜靠近光阑时，边缘较厚，边缘光线的体内行程可长于中心。若被移出两瞳重叠区的光线比保留的光线衰减更强，归一化重叠幅度可能提高。代价是原始光子数降低。相位和幅度共同决定结果，单靠负光焦度无法推断符号。

x4map.py 在原始真实折射率保持不变时计算上述灵敏度，用中心差分检查导数。在 branch_match43 上，对第 3 片施加灰玻璃的吸收谱，64 格点代理分数减少约 156.3 × 10⁻⁶，而相邻第 4 片的相同操作使其增加约 659.4 × 10⁻⁶。该分析只筛候选。后续必须用真实目录玻璃替换并联合修正色散、曲率和间距。

在现有目录中，MISC:Rubin-clear 与 MISC:Rubin-grey 的三个实折射率逐项完全相同。x4iso.py 比较这些真实材料的互换，断言二者的交点、方向和光程一致，再独立重算 256 网格的自相关。x4sky 在第 3 片使用透明版时为 0.004046554955，使用灰色版时为 0.003813129562，最低瞳平均透射率随之从 89.94% 降至 66.97%。这两个受控条件测得的是幅度作用，未把色散或离焦改动计入。透明版没有提交给官方评分器。

## 拉格朗日乘子与离散玻璃映射

设 x 是几何自由度，b 是八片玻璃的色散坐标和三线衰减系数。保留一个非零光焦度作坐标尺度，固定名义 EFL 和 F 数。令 g ≥ 0 包括中心厚度、边厚、间隙、球冠、后焦、总长、畸变和光阑支架间隙。搜索中还可加 12 个独立工程约束 T_fw ≥ τ。τ 的选择仅用于控制透光性。

评分残差 r 使用已有几何光学和复光瞳模型中的幅度与中心化相位分解，使 F = ‖r‖²/8。取拉格朗日函数和一阶条件

$$
\mathcal L=F-\mu^\top g,\qquad
\nabla_x F=G_x^\top\mu,\quad
\mu\ge0,\quad \mu_i g_i=0 .
$$

几何与材料的雅可比记为 J_x 和 J_b。给定实际材料跳变量 v，在活动集近似固定时求

$$
\min_d\;\frac18\lVert r+J_x d+J_b v\rVert^2
+\frac{\gamma}{2}\lVert D^{-1}d\rVert^2
\quad\text{使}\quad
G_xd+G_bv+g=0 \quad\text{于活动集上}.
$$

由活动约束的特解和零空间消去 d，得到材料空间上的二次模型。其一阶项包含约束乘子贡献 −G_bᵀμ。x4price.py 在模型中同时传播 log T 的一阶导数，对通量不足施加非负乘子惩罚，遍历离散目录进行分块更新。只允许第 3 片为灰玻璃。局部模型可能漏掉接触状态变化或给出过大的几何步。x4trial.py 通过二次修正恢复真实光线和活动接触，x4mount.py 再进行多阶带不等式的 SQP，直接约束 12 个透射率。x4T.py 的光谱凸包用于研究松弛情形，其中吸收谱暂按锚点玻璃固定。它既不是实际处方，也不构成原问题的严格下界。

均匀权重以外的相位界也需要区分。将上式 Z 的每一个复项改成绝对值后求和，可由三角不等式得到该处方固定幅度下的 MTF 上界，相应的分数下界保存在 x4iso.py 写出的 amplitude_bound 字段。这是单个处方的诊断量，不是所有玻璃与几何的全局界。


## 正式本地成绩与独立复核

| 处方 | 灰玻璃位置 | v2.1.0 合格分数 ↓ | 独立 256 网格重算 | 最低瞳平均透射率 | 121 视场最大几何 RMS 半径 |
|---|---|---:|---:|---:|---:|
| [x4pearl](models/x4pearl.optiland.json) | 1、8 | [0.00378424451849629](models/x4pearl.report.json) | [0.00378424451846685](runs/x4pearl_audit.json) | [25.57%](runs/x4pearl_iso_256.json) | [1.6384 µm](runs/x4pearl_ray_audit.json) |
| [x4sky](models/x4sky.optiland.json) | 3 | [0.00381312956157561](models/x4sky.report.json) | [0.00381312956163305](runs/x4sky_audit.json) | [66.97%](runs/x4sky_iso_256.json) | [2.3166 µm](runs/x4sky_ray_audit.json) |
| [x4azure](models/x4azure.optiland.json) | 3 | [0.00370943270914330](models/x4azure.report.json) | [0.00370943270919468](runs/x4azure_audit.json) | [67.04%](runs/x4azure_iso_256.json) | [1.8782 µm](runs/x4azure_ray_audit.json) |

x4azure 比本地旧处方 [trim3](models/trim3.report.json) 的 0.003919361165019478 降低 5.36%。在 x4azure 上进行[等折射率受控替换](runs/x4azure_iso_256.json)，仅把第 3 片换成 Rubin-clear，最低瞳平均透射率增至 89.71%，而分数变为 0.003914974635。在真实处方中，固定幅度的理想相位下界为 0.003445994661。x4sky 的相应下界为 0.003437571928，两者相近。x4sky 到 x4azure 的改进主要来自相位误差项降低，差额约 112.1 × 10⁻⁶。x4azure 的最大几何 RMS 半径仍大于双灰片 x4pearl 的 1.6384 µm。

x4azure 在 256 与 512 网格上分别用独立 Snell 光线和线性自相关复核，与评分器相比每个 MTF 分量的最大绝对误差小于 4.4 × 10⁻¹²。另做了 121 个半视场角的光线核对，[481 个半视场角共 4,474,743 条额外光线](runs/x4azure_fixed_rim.json)的最小非光阑表面净余量约 0.135 µm。[细分畸变](runs/x4azure_distortion.json)在 28.2261° 附近为 1.99980913%。[锥形支撑几何](runs/x4azure_support.json)检查通过。最薄空气间隙约 0.300 µm，中心厚度下限余量约 0.060 µm，总长余量约 0.120 µm。这里给出的名义处方不带装配公差保证，离散光线检查也不是全连续域证明。

[x4azure 的最终约束诊断](runs/x4au1_wave.json)使用局部 8 × 10 光瞳积分近似。自由几何梯度范数约 0.0022234，拟合非负乘子后的一阶残差约 4.20 × 10⁻⁷。在目标函数以 8 项平方损失平均、畸变以无量纲比例计的约定下，28.25° 负畸变活动约束的乘子约 0.010247。光阑处两个间隙约束的乘子约为 0.0001652 和 0.0001958 每 mm。该优化使用最低平均透射率 0.647 的工程门槛，最终处方的透射约束未绑定。局部一阶残差不证明全局最优，光瞳积分近似也不代替官方网格评分。

提交文件 SHA-256 为 f3bbbb60611ca91fe4ce32b9398f6ab0f38e8f1a0bbf590a0e5b7809b53dc3e5。

## 复现索引

使用现有 Optiland-WideAngle 目录的冻结 v2.1.0 及其依赖，令 P 指向配置该环境的 Python。以下命令应在具有相同模型与依赖的单独副本执行，避免重复写入已保存的结果。几何优化与本地评分均在 CPU 单核上进行，由共享温度和内存保护器管理。三片全目录筛选另用共享锁保护的 GPU FP64 短批次，见后文。对应运行的温度、显存和 CPU 记录在 runs/x4*.csv。未做等预算 GPU 基线比较。

```bash
export DEVICE_RMS=cpu RMS_CORE=22 RMS_DUTY=.15 RMS_TIMEOUT=22000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SLOT=4 WIDE_DSTEP=.125 WIDE_DLIMIT=.019998 WIDE_STOP=.0006
export WIDE_EMIN=23.52001 WIDE_FMIN=3.800002 WIDE_FULLSTOP=0 BRANCH_CONE=1 SLOPED_SUPPORT=1
function x4_guarded_python() {
    "$P" ../Optiland-Doublet/guard.py "$@"
}
x4_guarded_python x4demoA x4dual.py x4sky,x4demoD,,near
x4_guarded_python x4demoB x4trial.py x4demoD x4demoT quick 7
x4_guarded_python x4demoC x4price.py x4demoT7 x4demoM real
x4_guarded_python x4demoE x4lift2.py pilot x4demoM:x4demoN:3
x4_guarded_python x4demoF x4wave.py quick x4demoQ x4demoN3
x4_guarded_python x4demoG x4wave.py full x4demoZ x4demoQdemoN3
x4_guarded_python x4demoH x4price.py x4demoZdemoQdemoN3 x4demoFine real
x4_guarded_python x4demoI x4inject.py x4demoFine x4demoU quick 1
x4_guarded_python x4demoJ x4mount.py full x4demoA 0.647 x4demoU1
x4_guarded_python x4demoK x4finish.py x4demoAdemoU1 x4demoWinner
x4_guarded_python x4demoL x4iso.py x4demoWinner 256
x4_guarded_python x4demoR x4check.py x4demoWinner
```

原始落盘路径依次为 x4sky → x4db 放松模型第 7 项 → x4t7 → x4local 第 3 项 → x4n3 → x4qn3 → x4zqn3 → x4fine 第 1 项 → x4u1 → x4au1 → x4azure。候选序号从 0 开始。不同数值库对接近并列项的排序可能有影响。可从 [x4u1](models/x4u1.json) 开始重跑最后四步。前期收敛失败和过低通量的记录保留在 runs/ 中，其分数或代理值不可用于排名。OPD 与全光瞳比较全部沿用原始评分口径。

## 对局部预测的反证检查

1. [二阶检验](runs/x4azure_curvature.json)把焦度归一化和名义规格固定后，独立对 32 个几何变量、24 个色散变量和 24 个衰减变量求拉格朗日梯度的中心差分。近似 Hessian 的相对反对称分量为 1.71 × 10⁻⁷，四个随机方向的最大相对检验误差为 1.06 × 10⁻⁶。加入很小的正则项后，局部几何切空间 Hessian 的最小特征值为正，但连续材料的约化 Hessian 可为负。实际目录与非线性接触会截断这些方向，负特征值不能证明有更优的可实现处方。
2. [相邻两片及跨片组合筛选](runs/x4pairs.csv)保留了 175 个不同的真实材料组合。最靠前的三种代表性变更做了[非线性跟踪](runs/x4pairsB.log)。在相同 128 格点下，第 1 片变为 HOYA:TAFD37A 后的 0.00369132 略高于原材料的 [0.00368965](runs/x4u1_wave.json)。局部预测的微小优势未获确认。
3. 在 x4azure 上把几何搜索时的名义余量放大约 40 倍，最小中心空气间隙从 0.0003 mm 提到 0.012 mm。[快速设计 x4clearance](runs/x4clearance_wave.json) 的独立 256 格点代理结果为 0.00371884。该项没有完整提交文件、通光验证与评分器复核，用于估计可制造性余量的代价。
4. 固定 x4azure 真实目录选择后，进一步加密到 10 × 12 积分节点，[复算](runs/x4finalau1_wave.json)仅改善约 2.03 × 10⁻¹⁰。该观察不构成另一项正式成绩。

两种光阑支架方案、不同积分分辨率和初步失败方案不可直接混排。运行记录中的模型值、候选排序分数和违约罚函数都不是官方榜单值。

## 第 8 片配合第 3 片的同折射率对照

保留上面的高透射率方案后，另考查第 3 片为灰色、第 8 片为绿色的 [x4mint](models/x4mint.optiland.json)。它在[冻结评分器](models/x4mint.report.json)中以 **0.003698836263295025** 合格。[独立自相关](runs/x4mint_audit.json)为 0.00369883626330654。两者均经过第 8 片的新材料重新追迹。其[最低瞳平均透射率](runs/x4mint_iso_256.json)约 49.00%，[最差单光线透射率与 121 视场最大几何 RMS 半径](runs/x4mint_ray_audit.json)为 41.05% 和 2.394 µm。与 x4azure 相比，四个规定视场的分数改善 0.286%，最低瞳平均透射率下降 18.04 个百分点，独立中间视场的最低 20 lp/mm MTF 从 0.91783 降至 0.90652。选用时宜同时考虑这些差异。

第 8 片的选择来自一个简单的受控实验。Rubin-lowiron、clear、green、bronze、grey 在冻结目录中的三线实折射率相同。保持 x4mint 几何不变，x4iso2.py 验证目录折射率一致、逐面几何参数一致及抽样光线的交点、方向和光程一致，[独立重算](runs/x4mint_factorial.json)结果如下。除 grey + green 外，下表均为固定处方的物理对照，未交给官方评分器。

| 第 3 片 | 第 8 片 | 固定几何下的 256 格点重算 ↓ | 最低瞳平均透射率 |
|---|---|---:|---:|
| clear | clear | 0.003929138332 | 86.44% |
| grey | clear | 0.003727936714 | 65.41% |
| clear | green | 0.003898817080 | 64.76% |
| grey | green | 0.003698836263 | 49.00% |
| grey | bronze | 0.003668254665 | 39.09% |
| grey | grey | 0.003647097894 | 37.82% |

以 clear + clear 为对照，第 3 片独立效应约 −201.20 × 10⁻⁶，第 8 片绿色独立效应约 −30.32 × 10⁻⁶，二者交互项为 +1.22 × 10⁻⁶。该值表明本处方的两种单独作用大致可加，联合收益略小于简单相加。工程通量约束在[最终优化](runs/x4agreen5_wave.json)的 30° 红光视场绑定，乘子约为 5.40 × 10⁻⁵。以 49% 为下限的数值误差约为 6 × 10⁻¹⁰，非零误差应在工程应用中另外留量。

局部材料预测对活动集的遗漏非常敏感。对 x4mint 用 0.25° 角度步长、严格阈值筛选时，可能丢失 27.375° 附近的畸变约束，出现不可实现的约 0.00351 预测。[修正到 0.125°](runs/x4mintR.csv) 后，估计值回到 0.003699 附近。x4mintP 与 x4mintQ 是前期粗网格诊断，不能作为成绩。所有正式版本还通过细分畸变检查和独立支撑检查。

继续使用上一节的运行环境，可从 x4azure 的几何中间结果 x4au1 复现 x4mint。

```bash
x4_guarded_python x4demoM1 x4price.py x4au1 x4demoOpen real 0.63
x4_guarded_python x4demoM2 x4inject.py x4demoOpen x4demoOp quick 0
x4_guarded_python x4demoM3 x4route.py x4demoOp0,x4demoGreen2,quick,0.632,1
x4_guarded_python x4demoM4 x4route.py exchange,x4demoGreen2,x4demoGreen3,8,MISC:Rubin-green x4demoGreen3,x4demoGreen5,quick,0.490,1
x4_guarded_python x4demoM5 x4mount.py full x4demoAmp 0.49 x4demoGreen5
x4_guarded_python x4demoM6 x4finish.py x4demoAmpdemoGreen5 x4demoMint
x4_guarded_python x4demoM7 x4check.py x4demoMint
x4_guarded_python x4demoM8 x4iso2.py x4demoMint 256
```

## 第 3、8 片双灰对照转化为正式处方

[x4indigo](models/x4indigo.optiland.json) 在 v2.1.0 [本地正式合格，得分 0.0036441847308991302](models/x4indigo.report.json)，没有违规项。相对上一节固定几何的灰 + 灰对照，进一步联合优化几何改善约 2.91 × 10⁻⁶。[最低瞳平均体透射率](runs/x4indigo1_wave.json)为 36.70%，主要限制来自 30° 蓝光。[0.001° 网格与峰值细化](runs/x4indigo_distortion.json)得到最大绝对畸变 1.999835372%。该处方的玻璃透射率显著低于 x4azure，二者服务于不同折中。

[独立重算](runs/x4indigo_audit.json)给出 0.00364418473091840，256 和 512 网格各分量的最大 MTF 绝对偏差均小于 2.4 × 10⁻¹²。[121 视场光线复核](runs/x4indigo_ray_audit.json)的最差单光线体透射率 27.83%，最大几何 RMS 半径 2.491 µm。[额外 4,474,743 条光线](runs/x4indigo_fixed_rim.json)未见截光，[光阑支撑](runs/x4indigo_support.json)检查通过。提交文件 SHA-256 为 06da978876ef4738fa9a52c7de4e1d66a508256a0b220f1defc2c9ba032c83f7。

对最终 x4indigo 的[双片受控替换](runs/x4indigo_iso_256.json)表明，两片都使用透明版时分数为 0.003933643649。只保留第 3 片灰色时为 0.003730300587，只保留第 8 片灰色时为 0.003843972484，两片都为灰色时为 0.003644184731。几个处方之间光线几何与相位没有变化。

## 如何实测乘子的预测能力

给定玻璃与光路结构，记 V(τ) 为重新优化几何后的局部最优分数。若约束满足正则条件且接触集保持不变，透射率约束 T_fw − τ ≥ 0 的拉格朗日乘子之和就是 dV/dτ。x4shadow.py 在相同的 6 × 7 积分模型下选取 τ ± 0.001，并分别重优化几何。下表中，最后一列对得到的两副处方用独立线性自相关重算 256 格点之差。

| 设计 | 主要活动约束 | 乘子之和 | 同模型中心差分 | 独立 256 格点差分 |
|---|---|---:|---:|---:|
| [x4mint](runs/x4mint_price_check.json) | 30° 红光，τ = 0.490 | 5.330 × 10⁻⁵ | 5.338 × 10⁻⁵ | 5.495 × 10⁻⁵ |
| [x4indigo](runs/x4indigo_price_check.json) | 30° 蓝光，τ = 0.367 | 8.202 × 10⁻⁵ | 8.263 × 10⁻⁵ | 8.418 × 10⁻⁵ |

两者的同模型斜率相对误差分别约 0.16% 和 0.74%。乘子只支持局部外推。以 x4mint 为例，若把阈值从 49% 继续提高到 50.6%，第 3 片的中心厚度下限也会绑定，[快速复算](runs/x4green6_wave.json)的分数代价迅速上升。

```bash
x4_guarded_python x4demoI1 x4route.py exchange,x4mint,x4demoInd0,8,MISC:Rubin-grey x4demoInd0,x4demoInd1,full,0.367,1,2
x4_guarded_python x4demoI2 x4finish.py x4demoInd1 x4demoIndigo
x4_guarded_python x4demoI3 x4check.py x4demoIndigo
x4_guarded_python x4demoI4 x4iso.py x4demoIndigo 256
x4_guarded_python x4demoI5 x4shadow.py x4demoIndigo,0.367,0.001 x4demoMint,0.49,0.001
```

## 将光阑移到第三片的后球面

独立平面光阑受上下游面形限制。把第三片的后球面本身设为物理光阑面，在有效圆孔以外使用同心不透光环，可消去独立挡圈的轴向空间需求。每片玻璃的球面、折射和吸收都保留，光线直接瞄准球面上的实际交点，每个非光阑表面的通光半径另行按光束包络赋值。模型仍只有 8 片、16 个折射面、一个完整圆孔和一个平面感光面。

这一结构的第三片负透镜能以更大曲率提供瞳面幅度调制。大入射角还有两个必须独立控制的风险。

- 靠近全反射临界角时，某些下游表面的最大光线高度落在瞳面内部。初版 x4arc 因 4 条光线被裁切而无效。独立求解中在最后一面测得内点极值可超出边界估计约 0.0093 mm。后续把瞳面内部额外采样纳入所有通光孔径的确定和复核，未丢弃任何评分光线。
- 仅扩大孔径仍不够。x4halo、x4iris 在 30° 视场的 RMS 细分检验不通过，不可计作成绩。x4safe.py 在几何 SQP 中增加实际折射余弦约束。令 y₀、y₁ 是最高视场正向子午边缘光线穿过第三片前后表面的高度，h 是两交点实际轴向间距，v = y₁−y₀，k = c y₁，n 是玻璃折射率。在入射介质为玻璃、出射介质为空气时，Snell 定律给出

$$
\cos^2 t = 1-n^2\frac{(v\sqrt{1-k^2}+h k)^2}{v^2+h^2}.
$$

对三条谱线同时施加 cos²t ≥ 0.10²，将其直接加入不等式乘子系统。x4faceaudit.py 再从像面反向折射到物方，逐面核对入射和折射余弦。正向一阶灵敏度与随机方向中心差分的偏差见[导数复核](runs/x4safeTest.log)。此约束增加物理传播余量，同时使极近临界角的 RMS 求积误差大幅下降。

从 x4azure 和 x4indigo 出发分别获得 [x4sa10](runs/x4sa10_wave.json)、[x4si10](runs/x4si10_wave.json) 两条球面光阑支路。两者的 [16/32/64 环独立求积](runs/x4rmsA.log) 在 30° 半视场的 16→32 环 RMS 相对变化分别约为 0.0146%、0.0135%，比未加余弦约束时的 1.62%、1.13% 小得多。正式结果仅以对应 report.json 的 eligible 状态和 score 字段为准。

| 已通过原版 v2.1.0 的球面光阑处方 | 较小为优的四场分数 | 最低瞳平均体透射率 | 最低单光线体透射率 | 121 视场最大 RMS 半径 | 31 视场最低 MTF，20 lp/mm |
|---|---:|---:|---:|---:|---:|
| [单灰 x4arcA](models/x4arcA.optiland.json) | [0.003514152954061058](models/x4arcA.report.json) | [66.32%](runs/x4arcA_iso_256.json) | [61.77%](runs/x4arcA_ray_audit.json) | 1.8441 µm | [0.91782](runs/x4arcA_audit.json) |
| [双灰 x4arcI](models/x4arcI.optiland.json) | [0.003432137231683844](models/x4arcI.report.json) | [37.17%](runs/x4arcI_iso_256.json) | [27.90%](runs/x4arcI_ray_audit.json) | 1.8134 µm | [0.91756](runs/x4arcI_audit.json) |

两者均用独立复光瞳线性自相关及 256、512 网格通过复核，每个 MTF 分量与官方值相差不超过 4.4 × 10⁻¹²。每份处方还额外检查了 5,589,150 条光线，最小非光阑通光余量分别约 [0.137 µm](runs/x4arcA_fixed_rim.json)、[0.138 µm](runs/x4arcI_fixed_rim.json)。反向检查每份处方共 631,800 条光线，单灰[最小折射余弦为 0.10](runs/x4arcA_reverse.json)，发生在 30° 蓝光边缘。双灰[最小折射余弦为 0.10](runs/x4arcI_reverse.json)，发生在 30° 红光边缘。曲面上的同心挡光环可用径向宽度分别约 0.974 和 0.991 mm。

第 3 片在单灰 x4arcA 中由 Rubin-grey 替换成 Rubin-clear 后，保持几何不动，重算从 0.00351415 变为 0.00389964，说明深曲面配置下同一片玻璃的瞳面幅度调制收益较平面方案更明显。双灰 x4arcI 若只将第 8 片换成 Rubin-clear，固定几何即可测得 0.00347330，最低瞳平均体透射率约 64.74%。该项是受控实验。

**物理适用限制**　比赛只计目录材料的体吸收。出射余弦为 0.10 对应距法线约 84.26°，某些玻璃表面会产生很强的菲涅耳反射。x4fresnel.py 另按无镀膜、非相干、单程传播、每面 s/p 偏振功率透射率取平均的近似计算。若再计这些界面，最低瞳平均功率降至单灰 [14.34%](runs/x4arcA_fresnel.json)、双灰 [8.75%](runs/x4arcI_fresnel.json)。该近似没有模拟偏振态传递、窄气隙相干干涉或杂散光。角度、亮度与机械余量都需在实物研究中重新检验。这里没有将标量比赛分数解释为制成镜头后的实测性能。

```bash
x4_guarded_python x4demoS1 x4safe.py x4azure,x4demoSA,0.10,0.646,quick x4indigo,x4demoSI,0.10,0.332,quick
x4_guarded_python x4demoS2 x4rms.py x4demoSA x4demoSI
x4_guarded_python x4demoS3 x4face.py x4demoSA x4demoArcA
x4_guarded_python x4demoS4 x4face.py x4demoSI x4demoArcI
x4_guarded_python x4demoS5 x4faceaudit.py x4demoArcA
x4_guarded_python x4demoS6 x4faceaudit.py x4demoArcI
x4_guarded_python x4demoS7 x4iso.py x4demoArcA 256
x4_guarded_python x4demoS8 x4iso.py x4demoArcI 256
x4_guarded_python x4demoS9 x4fresnel.py x4demoArcA x4demoArcI
```

## 在球面光阑约束下重新配玻璃

单灰 [x4arcA](models/x4arcA.json) 和双灰 [x4arcI](models/x4arcI.json) 的玻璃组合最初来自平面光阑解。在球面光阑邻域重新投影后，两个方案的第二片均选出 OHARA:S-LAH79，第四片均选出 SUMITA:K-FIR97UV。继续把曲率、厚度、空气间隔与真实玻璃一起重新求解。

1. [x4bend.py](x4bend.py) 把三色 Snell 临界余量和最低瞳平均体透射率加入 [x4price.py](x4price.py) 的局部拉格朗日系统。用当前约束雅可比消去连续几何项，以二阶得分、最小通量的一阶对数和几何信赖域代价，对离散玻璃组合排序。该局部模型只提出方向。例如单灰[首选组合](runs/x4bendA1.csv)的线性预测最小约束值约为 −0.104，直接接受会有风险。
2. [x4tow.py](x4tow.py) 在材料参数空间内沿分段路径更新，保留一阶复光瞳变化，每步用非负约束乘子和二次修正恢复光路与机械可行性。最后只接受走到真实目录材料端点的路径。单灰从[第 0 行候选](runs/x4ta0_tow.json)出发，双灰从[第 2 行候选](runs/x4ti2_tow.json)出发。
3. [x4safe.py](x4safe.py) 固定玻璃后，以 cos t ≥ 0.091 重新联合优化全几何。两个方案的最小折射余弦均发生在 30° 红光子午正边缘，[16→32 环 RMS 相对差](runs/x4focusRMS.log)分别约 0.0401% 与 0.0132%。最后重新计算全孔径，序列化并通过原判分器。

| 处方 | 四个标准场的本地分数 | 最低瞳平均体透射率 | 最低单光线体透射率 | 121 视场最大 RMS 半径 | 31 视场最低 MTF，20 lp/mm |
|---|---:|---:|---:|---:|---:|
| [单灰 x4aurora](models/x4aurora.optiland.json) | [0.003416943200513691](models/x4aurora.report.json) | [67.09%](runs/x4aurora_iso_256.json) | [62.18%](runs/x4aurora_ray_audit.json) | 1.4107 µm | [0.92614](runs/x4aurora_audit.json) |
| [双灰 x4nova](models/x4nova.optiland.json) | [0.003404636990969557](models/x4nova.report.json) | [36.37%](runs/x4nova_iso_256.json) | [27.07%](runs/x4nova_ray_audit.json) | 1.8100 µm | [0.91756](runs/x4nova_audit.json) |

独立线性自相关在 256 和 512 网格下与原评分器逐项 MTF 的最大差异小于 6.7 × 10⁻¹²。每套处方 631,800 条反向光线的方向分量误差小于 1.7 × 10⁻¹⁴。名义最小空隙仅有 0.30 µm，最小非光阑通光余量约为 0.14 µm。无镀膜单程近似下，最低平均功率仅有单灰 [15.19%](runs/x4aurora_fresnel.json) 和双灰 [8.95%](runs/x4nova_fresnel.json)。

固定几何后把第三片换成 Rubin-clear，单灰从 0.00341694 升到 0.00384003。双灰中仅替换第八片，从 0.00340464 升到 0.00344188。若两片同时换成 Rubin-clear，升到 0.00388349。这些替换的三条实折射率均保持不变，分数差异来自体吸收幅度随瞳坐标变化。双灰标称同配方下第二个吸收元件的额外贡献较小，其能量开销值得单独考察。

```bash
x4_guarded_python x4demoB1 x4bend.py x4arcA,x4demoBA,0.645,0.10 x4arcI,x4demoBI,0.350,0.10
x4_guarded_python x4demoB2 x4tow.py x4demoBI:x4demoTI:0.1:0.35:2 x4demoBA:x4demoTA:0.1:0.643:0
x4_guarded_python x4demoB3 x4safe.py x4demoTA0,x4demoTAH,0.091,0.65,local x4demoTI2,x4demoTIH,0.091,0.350,local
x4_guarded_python x4demoB4 x4rms.py x4demoTAH x4demoTIH
x4_guarded_python x4demoB5 x4face.py x4demoTAH x4demoAurora
x4_guarded_python x4demoB6 x4face.py x4demoTIH x4demoNova
x4_guarded_python x4demoB7 x4faceaudit.py x4demoAurora
x4_guarded_python x4demoB8 x4faceaudit.py x4demoNova
x4_guarded_python x4demoB9 x4iso.py x4demoAurora 256
x4_guarded_python x4demoB10 x4iso.py x4demoNova 256
x4_guarded_python x4demoB11 x4fresnel.py x4demoAurora x4demoNova
```

## 高通量支路和放大机械余量的对照

用上述方法从 x4aurora 再作一次离散搜索。只更换第 1 片和第 8 片，分别选 CDGM:H-ZLAF68C 和 HIKARI:J-LAK18 后，允许所有几何重新平衡。单灰 [x4horizon](models/x4horizon.optiland.json) 的评分降低约 0.64%，最低瞳平均体透射率从 67.09% 升到 67.57%。[固定几何清玻璃对照](runs/x4horizon_iso_256.json)为 0.00383814052。

[连续变量乘子](runs/x4horizon0_wave.json)显示，第三片后的最小轴向空隙代价约为 0.00133/mm，而第五片后的相应代价只约为 4.93 × 10⁻⁷/mm。透射率约束在该解上留有余量。第三片与第四片相邻球面接近同曲率，故值得研究在该处保留一个真实胶合界面的可行性。消去空气会改变折射定律中的临界角条件，乘子本身不能预测消去空气后的新最优值。

[x4margin.py](x4margin.py) 还从 x4aurora 出发，以四段连续变形放大中心、边缘、间距、畸变与焦距余量。所得 [x4robust](models/x4robust.optiland.json) 明显增大名义余量，同时仍优于用于比较的外部成绩 0.0038578179。以下是同一评测器与独立光线检查结果。这里对机械余量的研究尚未加入制造误差、镜片偏心、温度、镀膜设计等统计公差，不能解释为实际良率证明。

| 项目 | 单灰 x4horizon | 单灰 x4robust |
|---|---:|---:|
| 本地合格分数 | [0.003394983090163854](models/x4horizon.report.json) | [0.003625866694721175](models/x4robust.report.json) |
| 有效焦距和名义 F 数 | 23.52001 mm，3.800002 | 23.54 mm，3.81 |
| 独立复光瞳重算 | [0.003394983090086830](runs/x4horizon_audit.json) | [0.003625866694782630](runs/x4robust_audit.json) |
| 30,001 点与局部极值精化的最坏畸变 | [1.9998354%](runs/x4horizon0_distortion.json) | [1.9900285%](runs/x4reserve_distortion.json) |
| 最小空气间隔 | 0.30 µm | 30.03 µm |
| 5,589,150 条光线检查中的非光阑最小通光余量 | [0.140 µm](runs/x4horizon_fixed_rim.json) | [13.736 µm](runs/x4robust_fixed_rim.json) |
| 最小折射余弦 | 0.0910 | 0.4636 |
| 121 场最大 RMS 半径 | [1.4467 µm](runs/x4horizon_ray_audit.json) | [1.7443 µm](runs/x4robust_ray_audit.json) |
| 31 场最低 MTF，20 lp/mm，96 网格 | 0.92616 | 0.91878 |
| 最低平均体透射率 | 67.57% | 67.01% |
| 无镀膜单程近似的最低平均透射率 | [15.12%](runs/x4horizon_fresnel.json) | [15.48%](runs/x4robust_fresnel.json) |
| 无镀膜单程近似的最暗单条光线透射率 | 2.74% | 12.69% |

```bash
x4_guarded_python x4demoH1 x4bend.py x4tah,x4demoB2A,0.642,0.091
x4_guarded_python x4demoH2 x4tow.py x4demoB2A:x4demoAA:0.091:0.646:0
x4_guarded_python x4demoH3 x4safe.py x4demoAA0,x4demoH0,0.091,0.650,local
x4_guarded_python x4demoH4 x4margin.py x4tah x4demoR0
x4_guarded_python x4demoH5 x4rms.py x4demoH0 x4demoR0
x4_guarded_python x4demoH6 x4face.py x4demoH0 x4demoHorizon
x4_guarded_python x4demoH7 x4face.py x4demoR0 x4demoRobust
x4_guarded_python x4demoH8 x4faceaudit.py x4demoHorizon
x4_guarded_python x4demoH9 x4faceaudit.py x4demoRobust
x4_guarded_python x4demoH10 x4fresnel.py x4demoHorizon x4demoRobust
x4_guarded_python x4demoH11 x4iso.py x4demoHorizon 256
x4_guarded_python x4demoH12 x4iso.py x4demoRobust 256
```

## 胶合球面光阑与 Snell 临界角

x4horizon 的两个相邻球面接近同曲率，第三片后仍保留一层真实空气。设从第三片、空气到第四片的折射率为 n₃、1、n₄。令 i 表示玻璃内的入射角。当两个面重合且法向一致时，光线切向波矢大小

$$
q=n_3\sin i
$$

在折射时守恒。空气层哪怕很薄，在几何光学中也要求 q < 1 才能完整透过。若在第三、四片之间直接放置唯一玻璃界面，传播条件变为 q < n₄。两种结构在 q < 1 的同曲率极限下有相同的光线映射。在 1 < q < n₄ 时，只有后一种具备这一实际光路。故胶合能解除部分强曲率下的全反射限制，同时也引入第三、四片共用最大机械半径的要求。后一项可能反过来缩小可行域，不能仅凭界面数量推断最终评分。

冻结版 RULES.md 第一节第 3 条允许在胶合面上放置光阑，第二节要求只保留单个共享界面。实现采用 8 片、15 个物理面。第三、四片只有一个共享球面，其上有规定半径的圆形通光孔。机械半径取第三片前表面、共享面与第四片后表面最大通光半径。对所有球面逐对检查共用机械半径上的轴心与边缘间距。

[x4contact.py](x4contact.py) 在第三片后表面光焦度 p = (1−n₃)c₅、第四片前表面光焦度 s = (n₄−1)c₆、间隔 d 的初始近轴等效条件下，取共同曲率

$$
c_*=\frac{p+s-dps}{n_4-n_3}.
$$

在几何求导的 16 个数组位置中，第一个重合位置对方向为恒等映射，前后介质均为第三片玻璃，第二个位置给出唯一的真实玻璃到玻璃折射。两个位置共用曲率，间距恒为零。对导数同时施加这个等式约束。独立复算、[原生文件导出](x4glue.py)和判分器全部使用 15 个实际折射面。两种表示在离散端点上分开追迹，[光程、方向和振幅一致性测试](runs/x4jointA.log)的最大绝对差约 1.3 × 10⁻¹³。实际可行性不依赖任何重合面或附加光学元件。

[玻璃与几何联合求解器](x4couple.py) 还显式处理离散材料造成的实际曲率重参数化。把各面按名义折射率 n₀ = 1.65 表示时，公共物理曲率等价于

$$
z_6=z_5\,\frac{n_4-1}{n_3-1}.
$$

当第四片的色散坐标变化时，分子对 d 线折射率的依赖也进入约束雅可比。第三片保持 Rubin-grey。该变换只用于连续搜索，真实端点仍使用冻结目录内的玻璃，真实处方只包含一个球面曲率。

### 双灰 x4delta 的实证

以 [s4e](models/s4e.optiland.json) 为起点，保持其八种玻璃、原评分器与光学规格。将第三、四片的两张相向球面合并成一张真实折射面，再从 [x4j03](runs/x4j03_wave.json) 延续至 [x4jI](runs/x4jI_wave.json)。不同阶段采用 34.0% 和 32.8% 的最低平均体透射率设计目标。[本地合格分数 0.003055646760620126](models/x4delta.report.json) 相对 s4e 的 0.003259299387309005 降低约 6.25%，相对同玻璃的 s4g 的 0.0032576982793172 降低约 6.20%。该对照包含结构改变和后续几何重新优化，尚未作等预算算法速度比较。

[反向 Snell 逐瞳采样](runs/x4delta_glassq.json)在 30° 视场的蓝光子午正边缘得到 q = 1.237921，入射与出射介质折射率分别为 1.529016 和 1.462342。故该光线在实际玻璃界面上可以折射，在相同法向的玻璃到空气界面上必然全反射。按 128 径向高斯点、512 等分方位角计算，30° 蓝光约有 17.424% 的归一化瞳面积满足 q > 1，占这组光线透过玻璃后总功率的约 13.992%。12 组场色中，把求积网格改为 64 × 256 后这一面积比例的最大变化约为 0.093 个百分点。这个传播域变化解释了更大球面曲率的可行性。

- [复光瞳自相关](runs/x4delta_audit.json)的 256 网格分数为 0.003055646760511093。256、512 网格逐项 MTF 误差不超过 6.1 × 10⁻¹²，31 视场的 96 网格最低 MTF 为 0.92777。
- [独立 121 场检查](runs/x4delta_ray_audit.json)的最大 RMS 半径为 1.7095 µm，最暗单条光线的体透射率为 23.19%。[连续视场极值](runs/x4jI_distortion.json)最大畸变为 1.99980086%。[额外 5,589,150 条光线](runs/x4delta_fixed_rim.json)的最小非光阑余量约 0.153 µm。与未胶合方案相比，全系统最小折射余弦提高至 0.49945。
- [同实折射率对照](runs/x4delta_iso_256.json)中，若把第 8 片换成 Rubin-clear，几何不变，得分为 0.00308825833，最低瞳平均体透射率由 32.80% 升至 58.62%。若两片都换，得分为 0.00374974352。这说明该配方的主要幅度收益来自第 3 片。清玻璃替换值均为独立重算。
- [无镀膜单程近似](runs/x4delta_fresnel.json)的最低平均透射率约 9.46%，最暗单条光线约 5.98%。尽管先前第三、四片之间的狭小空气层已删除，第五片之后仍保留约 0.30 µm 名义空气间隔。用胶合组机械半径乘共享面曲率得到约 0.99650。高度弯曲而且胶合层未建模，仍需单独论证制造与装调。

```bash
x4_guarded_python x4demoJ1 x4contact.py s4e,x4demoJ03,0.34,1,quick
x4_guarded_python x4demoJ2 x4contact.py x4demoJ03,x4demoJI,0.328,1,fine
x4_guarded_python x4demoJ3 x4glue.py x4demoJI x4demoDelta
x4_guarded_python x4demoJ4 x4faceaudit.py x4demoDelta
x4_guarded_python x4demoJ5 x4glassq.py x4demoDelta
x4_guarded_python x4demoJ6 x4glue.py flux x4demoDelta
x4_guarded_python x4demoJ7 x4iso.py x4demoDelta 256
```

### 胶合双灰的中间视场

[x4field.py](x4field.py) 用与正式赛题相同的 256 × 256 瞳网格，在 0° 到 30° 每隔 0.5° 增算两个方向和五个频率的多色 MTF。[逐项数据](runs/x4delta_angles_61.csv)和[摘要](runs/x4delta_angles_61.json)显示，10、20、40、80、100 lp/mm 的全场最低 MTF 分别为 0.96460、0.92737、0.85095、0.69420、0.61631。20 lp/mm 最低值发生在 30° 子午方向。按 61 个场等权平均的 20 lp/mm 均方差为 0.00293539。该项描述离散标准场之外的性能，正式得分仍取原始四场。调用方式为 `x4_guarded_python x4demoJ8 x4field.py x4demoDelta,61`。

## 在固定透光目标下重算每个换材组合的约束乘子

在两个或三个位置换材时，当前接触的机械边界往往会释放。让所有接触一直保留，局部预测会错过新解。另一方面，把局部线性化外推到整个目录也有风险。例如 [x4jmenuW 的前四行](runs/x4jmenuW.csv)看似接近 0.00295，[连续延拓](runs/x4jointW2.log)却均未到达真实玻璃端点。这类未完成结果不列作可用处方。

为此，[x4sparse.py](x4sparse.py) 对候选玻璃的子集逐一重算带非负乘子的局部二次规划。令 x 表示几何变量，v 为各片三色实折射率的坐标和三色体吸收系数，b 是目标函数梯度，H 是复光瞳残差的 Gauss–Newton 近似海森矩阵，g ≥ 0 为当前几何、畸变与通量不等式。对于确定的真实目录跳变 Δv，求

$$
\min_{p}\ \frac12 p^\top (H_{xx}+\gamma S^{-2})p
  +(b_x+H_{xv}\Delta v)^\top p,\qquad
g+J_v\Delta v+J_xp\ge 0.
$$

其中 S 按曲率坐标、厚度与焦平面分别设置尺度。保留所有几何方向及本次涉及的材料坐标。每次重新计算非负乘子，允许边缘厚度、畸变、曲率上限、亮度约束和轴向净空改变活动状态。再把纯换材的一阶与二阶项加回，按所需几何运动量修正排序。最终选出的离散组合仍须经过非线性光线追踪延拓、真实目录端点再优化与原判分器验证。此法仅给出局部模型内的候选顺序，无法证明全局最优。

[第八片的 92 个候选](runs/x4sparkw.log)中，按最低平均体透射率 63.1% 的局部目标，Rubin-lowiron 排在第一位。其三色实折射率与 Rubin-grey、Rubin-clear 完全相同，三色功率吸收系数依次约为 0.000871、0.001890、0.003695 mm⁻¹。改用 Rubin-lowiron 后再平衡几何，得到 [x4slate0](runs/x4slate0_wave.json)，独立估计约为 0.00309175，未作正式分数。此点的[乘子诊断](runs/x4slate0_prices.json)中，30° 蓝光透射率下限的乘子约为 8.76 × 10⁻⁵，几何自由梯度范数约为 3.79 × 10⁻³，拟合非负乘子后的残差约为 5.99 × 10⁻⁸。

## 逐项分解复瞳的对比度损失

在一个场、一个方向、一个波长和一个整数像素平移量下，以 Aₚ 表示实振幅，E = Σₚ Aₚ²。令 P 是平移两端都位于圆瞳内的有序样本对。Z 是三色登记后、两整数位移线性插值后的多色复传递值，β = arg Z。令 θₚᵩ 为单对像素的相位差，包含色差登记和对应方向的共轭符号。对某一波长、某一整数位移，定义三项

$$
B=1-\frac{\sum_{(p,q)\in P}(A_p^2+A_q^2)}{2E},\quad
D=\frac{\sum_{(p,q)\in P}(A_p-A_q)^2}{2E},\quad
H=\frac{\sum_{(p,q)\in P} A_pA_q[1-\cos(\theta_{pq}-\beta)]}{E}.
$$

B 是两端未配对的瞳边功率，D 是重合区域内部的振幅不匹配，H 是共同相位参考下的剩余相位差。三项均非负。展开 D 中的平方后，B+D 等于一减去归一化振幅自相关。再加 H，用与原评分相同的波长和整数平移权重求平均，便得到

$$
1-|Z|=\overline B+\overline D+\overline H .
$$

进一步令 u 和 v 分别表示原配方与第三片换成 Rubin-clear 后的三项平均值向量，dᵤ 和 dᵥ 是两向量各分量的和。因为 dᵥ²−dᵤ² = (dᵥ+dᵤ)Σᵢ(vᵢ−uᵢ)，可把两镜头的四场、双方向评分差精确分配给这三项。该恒等式无须弱相位近似，也没有把不同波长的 MTF 绝对值直接相加。实现见 [x4loss.py](x4loss.py)。

## 单灰胶合支路的候选生成流程

从合格双灰所用的中间模型 x4j03 出发，把第 8 片换成 Rubin-lowiron，再沿两条路线前进。第一条优先给出足够的机械半径和轴向余量，第二条保持高平均体透射率并继续优化玻璃。

[机械余量方案](x4jointmargin.py)从 x4slate0 出发。以 5 个小步把最小空气间隔提高至 30 µm，名义焦距调整为 23.54 mm，F 数调整为 3.81，曲率乘机械半径的上限从 0.9965 收紧为 0.95，畸变设计上限收紧到 1.99%。最后以 256 网格积分重新优化。对应 [x4brook 文件](models/x4brook.optiland.json) 已获 [0.003122488441877523](models/x4brook.report.json) 本地正式合格分数。冻结规则允许的名义焦距、光圈、畸变范围未变。

[换材方案](runs/x4wm45.csv)从相同的低铁玻璃起点 x4lowiron 出发，对第 4、5 片附近 600 个目录组合逐一重算带约束的几何二次规划。排名第一的方案选取 SUMITA:K-PFK85 与 SUMITA:K-PSFn202。在真实端点重新优化后得到 [x4star0](runs/x4star0_wave.json)，独立估计为 0.00305608，最低平均体透射率 65.23%。随后用 [x4adjoin.py](x4adjoin.py) 在 9 组换材位置上重复筛选，[排序第一的组合](runs/x4starM_choices.json)再将第 2、4 片变为 OHARA:PBM28W、SCHOTT:N-FK51A。进入此支路的分数仍须以具体模型的正式报告为准。

```bash
x4_guarded_python x4demoP1 x4mutual.py replace x4j03 x4demoLow 8 lowiron
x4_guarded_python x4demoP2 x4contact.py x4demoLow,x4demoSlate,0.63,1,fine
x4_guarded_python x4demoP3 x4mutual.py prices x4demoSlate x4demoSlate 0.63
x4_guarded_python x4demoP4 x4jointmargin.py x4demoSlate,x4demoRes,100,.95,.612,23.54,3.81,.0199
x4_guarded_python x4demoP5 x4glue.py x4demoRes x4demoBrook
x4_guarded_python x4demoP6 x4faceaudit.py x4demoBrook
x4_guarded_python x4demoP7 x4sparse.py x4demoLow,x4demoWM45,45,25,0.63,0.0000012
x4_guarded_python x4demoP8 x4couple.py tow x4demoWM45 x4demoZP 0 0.625
x4_guarded_python x4demoP9 x4contact.py x4demoZP0,x4demoStar,0.650,1,fine
x4_guarded_python x4demoP10 x4adjoin.py rank x4demoStar x4demoStarM 12+14+24+26+45+47+67+28+18 24 .647 .0000012 6
x4_guarded_python x4demoP11 x4adjoin.py lift x4demoStarM x4demoStarL .644
x4_guarded_python x4demoP12 x4contact.py x4demoStarL0,x4demoLumen0,0.65,1,fine
```

### 放大余量后的独立复核

[x4brook 的正式报告](models/x4brook.report.json)和[独立自相关](runs/x4brook_audit.json)的分数相差约 2.25 × 10⁻¹³。最低瞳平均体透射率为 61.20%，[无镀膜单程估算](runs/x4brook_fresnel.json)的最低平均透射率为 17.49%，最暗单条光线约为 14.04%。[最小非光阑余量](runs/x4brook_fixed_rim.json)为 15.27 µm，[全系统最小折射余弦](runs/x4brook_reverse.json)为 0.53168。[0.001° 视场扫查与局部极值精化](runs/x4jreserve_distortion.json)得到的最大畸变为 1.990014%，[121 视场最大 RMS 半径](runs/x4brook_ray_audit.json)为 1.5097 µm。

在 [61 个角度的 256 网格复核](runs/x4brook_angles_61.json)中，该处方 20 lp/mm 最低 MTF 为 0.92740，10、40、80、100 lp/mm 最低 MTF 分别为 0.96457、0.85101、0.69428、0.61649。其最弱角度上的表现与 x4delta 相近，但原四场平均平方损失略高。两者的玻璃、几何与预留量均有差异，不将这一组非受控对照用于测量任一单独参数的影响。

```bash
x4_guarded_python x4demoQ1 x4iso.py x4demoBrook 256
x4_guarded_python x4demoQ2 x4glue.py flux x4demoBrook
x4_guarded_python x4demoQ3 x4glassq.py x4demoBrook
x4_guarded_python x4demoQ4 x4field.py x4demoBrook,61
```

### 高通量单灰 x4lumen

[正式镜头文件](models/x4lumen.optiland.json) 经本地冻结 v2.1.0 判分为 [0.003029816240063338](models/x4lumen.report.json)，合格且零违规项。相对 x4delta，分数进一步降低约 0.85%，最低瞳平均体透射率从 32.80% 提高到约 65.41%。该处方的玻璃与几何均已改变，因此不能把收益单独归于移除第二片灰玻璃。其第 8 片为 Rubin-lowiron，保留了第 3 片的 Rubin-grey 和胶合球面光阑。

[物理预检](runs/x4lumen_face.json)给出最小空隙 0.316 µm，共享面曲率乘机械半径约 0.99650，共同机械半径约 5.664 mm。该处方比 x4brook 更接近规则边界，仍主要用于名义光学比较。

```bash
x4_guarded_python x4demoL1 x4glue.py x4demoLumen0 x4demoLumen
x4_guarded_python x4demoL2 x4faceaudit.py x4demoLumen
x4_guarded_python x4demoL3 x4iso.py x4demoLumen 256
x4_guarded_python x4demoL4 x4glue.py flux x4demoLumen
x4_guarded_python x4demoL5 x4glassq.py x4demoLumen
x4_guarded_python x4demoL6 x4field.py x4demoLumen,61
```

### 单灰方案与光瞳损失的直接检验

[x4lumen 的独立复核](runs/x4lumen_audit.json)与原判分器分数差约为 8.4 × 10⁻¹⁴。两种网格的逐方向 MTF 与原值相差不超过 1.22 × 10⁻¹¹。[121 个视场](runs/x4lumen_ray_audit.json)最大 RMS 半径为 1.4745 µm。[61 场、256 网格](runs/x4lumen_angles_61.json)的 10、20、40、80、100 lp/mm 最低 MTF 依次为 0.96552、0.92931、0.85437、0.69871、0.62077。20 lp/mm 最弱处为 30° 子午方向，61 场等权均方差为 0.00291721。按 24 环、96 方位的[无镀膜标量估计](runs/x4lumen_fresnel.json)，最低瞳平均功率为 18.82%，最暗单条光线约为 14.74%。

将每一场的三个非负损失分量分别乘以总 MTF 缺额，再按官方场和方向权重平均，能精确拆分平方损失。下表右三列是将第三片由 Rubin-clear 改为 Rubin-grey 时，按前述对称乘积恒等式得到的评分降低量。保持其余全部材料、几何、成像位置、实折射率不变。负值表示该项拖累了改善。

| 处方 | 边缘功率占比 | 瞳内振幅不匹配占比 | 相位项占比 | 边缘功率贡献，×10⁻⁶ | 不匹配贡献，×10⁻⁶ | 相位项贡献，×10⁻⁶ |
|---|---:|---:|---:|---:|---:|---:|
| [x4lumen](runs/x4lumen_loss.json) | 95.742% | 0.121% | 4.137% | 700.33 | −7.69 | 5.63 |
| [x4delta](runs/x4delta_loss.json) | 95.553% | 0.143% | 4.304% | 659.50 | −7.31 | 5.39 |
| [x4brook](runs/x4brook_loss.json) | 96.151% | 0.097% | 3.753% | 622.91 | −6.25 | 4.12 |

因此在这三套具体几何上，第三片灰玻璃奏效的主要机制是减小两端未配对的瞳边能量。瞳内振幅不匹配略有增加。真实波像差相位未变，相位项的小幅变化来自瞳面权重及复传递量平均方向的改变。以上分量占比只对应这里的分解方法和频率。

[x4factor.py](x4factor.py) 利用三色实折射率完全相同的五种目录玻璃，分别在第 3、8 片枚举 25 组透光对照。由固定几何下的光程差与真实玻璃的体吸收重建复光瞳，保留原始频率标定和色差登记。以 [x4lumen](runs/x4lumen_factor.json) 为例，固定第 3 片为 Rubin-grey，只更换第 8 片的结果如下。这些数字只用来筛选后续处方，只有原配方在本节作为本地正式成绩引用。

| 第 8 片玻璃 | 独立估算分数 | 最低瞳平均体透射率 |
|---|---:|---:|
| Rubin-lowiron，原配方 | 0.00302981624 | 65.41% |
| Rubin-clear | 0.00302687717 | 61.36% |
| Rubin-green | 0.00301419375 | 45.25% |
| Rubin-bronze | 0.00300183185 | 37.43% |
| Rubin-grey | 0.00299473352 | 34.61% |

```bash
x4_guarded_python x4demoQ5 x4loss.py x4demoDelta x4demoLumen x4demoBrook
x4_guarded_python x4demoQ6 x4factor.py x4demoLumen x4demoDelta x4demoBrook
```

### 亮度乘子的精度

[x4Jshadow.py](x4Jshadow.py) 以 x4slate0 为中心，保持八种材料不变，对最低瞳平均体透射率分别取 0.629、0.630、0.631。每个目标都在相同几何约束下重新优化。在 0.630 处，由 30° 蓝光对应的非负拉格朗日乘子给出的局部斜率为 8.75946 × 10⁻⁵。三次重新优化后的[中心差分](runs/x4slate0_price_test.json)给出 8.75855 × 10⁻⁵，与预测相差约 0.0103%。换用独立 256 网格逐瞳积分求差分，得到 8.82569 × 10⁻⁵，相差约 0.756%。这支持了该点附近亮度与成像质量交换关系的一阶预测。跨越机械或材料活动边界后仍需重新求解。

```bash
x4_guarded_python x4demoQ7 x4Jshadow.py x4demoSlate .630 .001
```

### 胶合面上超过空气传播上限的瞳面积

q > 1 的区域边界很陡。把阈值函数直接放在高斯网格上，面积估计会受网格位置影响。为进一步检查，[x4qedge.py](x4qedge.py) 固定方位角后先以 33 个径向位置查找跨越点，再对每个符号变化区间二分 33 次。每个区间 [r₁,r₂] 的归一化面积权重为 r₂²−r₁²。按反射对称性在半个瞳面上对 384、768 和 1,536 个中点角积分。以下为 30° 视场最后一层的结果。

| 处方 | F 线超过范围的面积 | d 线 | C 线 | 最后两层面积分数最大差 |
|---|---:|---:|---:|---:|
| [x4lumen](runs/x4lumen_qedge.json) | 20.870% | 20.850% | 20.829% | 1.22 × 10⁻⁷ |
| [x4delta](runs/x4delta_qedge.json) | 17.424% | 17.430% | 17.420% | 9.78 × 10⁻⁸ |
| [x4brook](runs/x4brook_qedge.json) | 14.185% | 14.199% | 14.192% | 2.56 × 10⁻⁷ |

上述收敛差用于量化数值一致性，未给出对采样之外所有根的区间证明。x4lumen 的[最大 q 约为 1.27776](runs/x4lumen_glassq.json)，仍小于两侧玻璃折射率。对这类大曲率处方，考察共享界面的切向波矢比只看空气到空气近轴矩阵更能说明联合玻璃与几何优化的作用。

[主要球面光阑处方核验表](runs/x4_spherical_confirmations.csv)由 [x4index.py](x4index.py) 生成，包含原生文件路径、SHA-256、正式得分、独立重算误差、功率、几何和中间视场检查指标。原始提交、评测状态、文件摘要和复核记录须彼此吻合才列入。

```bash
x4_guarded_python x4demoQ8 x4qedge.py x4demoLumen x4demoDelta x4demoBrook
```

### 固定 x4lumen 几何时的离散最优性范围

在 [x4lumen 的 25 组等实折射率对照](runs/x4lumen_factor.json)里，要求四场三色最低瞳平均体透射率不低于 65% 时有 10 组满足要求，原方案 Rubin-grey / Rubin-lowiron 的分数最低。将最低要求依次改为 61%、45%、34%，分别有 12、20、25 组满足，对应的最优第 8 片依次变为 Rubin-clear、Rubin-green、Rubin-grey。第 3 片均为 Rubin-grey。这里穷举的是固定几何下两个位置各五种指定材料的有限集合，不对改变曲率、其他材料或更一般结构后的全局最优性作推断。

## 继续沿单灰高通量方向优化

以 x4lumen 的未导出端点 x4lumen0 为起点，放开更多相邻玻璃组合，单灰的第 8 片暂时保持 Rubin-lowiron。以下两次更新分别检查了主动约束改变，以及大步长导致局部模型失败的情况。

1. [首轮联合投影](runs/x4lumM_choices.json)将第 4 片换成 OHARA:S-FPL51Y，第 6 片换成 OHARA:LAH78。将估计的几何位移一次应用到新谱坐标时，[直接试算](runs/x4secondStep.log)超过球冠允许范围。改用渐进换材、每一步重新恢复可行性后，[同一组合走到了真实端点](runs/x4lumReach.log)。几何重新优化后的 [x4shine0](runs/x4shine0_wave.json) 独立估计为 0.00302051，最低平均体透射率为 65.36%。
2. [第二次投影](runs/x4rubyM_choices.json)再将第 6 片从 OHARA:LAH78 换成 SUMITA:K-LaSFn22。完成[延拓](runs/x4shineK.log)和联合几何优化后，[x4ruby0 的 256 网格估计](runs/x4ruby0_wave.json)为 0.00301717439，最低平均体透射率 65.22%。[乘子复核](runs/x4ruby0_prices.json)的几何梯度范数约为 3.27 × 10⁻³，拟合约束乘子后的残差约为 1.60 × 10⁻⁸。这两个数值对应 8 × 10 的压缩求积模型，不能保证物理空间全局最优。

```bash
x4_guarded_python x4demoU1 x4adjoin.py rank x4demoLumen0 x4demoLM 12+14+16+24+25+26+45+46+47+48+57+67+28+18+58+78 36 .64 .0000008 10
x4_guarded_python x4demoU2 x4direct.py x4demoLM,x4demoLD,all,0.64,12
x4_guarded_python x4demoU3 x4couple.py tow x4demoLM x4demoLK 0+1 0.63
x4_guarded_python x4demoU4 x4contact.py x4demoLK0,x4demoShine,0.65,1,fine
x4_guarded_python x4demoU5 x4adjoin.py rank x4demoShine x4demoRM 12+14+16+24+26+45+46+47+57+67+28 31 .645 .0000007 6
x4_guarded_python x4demoU6 x4adjoin.py lift x4demoRM x4demoRL .642
x4_guarded_python x4demoU7 x4contact.py x4demoRL0,x4demoRuby0,0.65,1,fine
x4_guarded_python x4demoU8 x4mutual.py prices x4demoRuby0 x4demoRuby0 0.65
```

### x4prism 提高了高通量方案的机械余量

在 x4lumen 起点上，用相同方法放大机械余量。保持 8 片、15 面、第三与第四片共享球面光阑以及原有材料，最终焦距 23.54 mm，名义 F 数为 3.81。[原生文件](models/x4prism.optiland.json)获[官方口径本地分数 0.003072329647019706](models/x4prism.report.json)，最低平均体透射率 65.85%。比同样采用较宽几何余量的 x4brook 分数降低约 1.61%，平均体透射率下界提高约 4.65 个百分点。

[x4prism 机械预检](runs/x4prism_face.json)的最小空气间隙为 31.58 µm，最小中心厚度为 2.006 mm，最小边厚为 1.00667 mm，共享球面曲率与机械半径的乘积为 0.94960。[最大绝对畸变](runs/x4lumenR_distortion.json)约为 1.99003%。相较 x4lumen，名义间隙增加约两个数量级，四场评分增加约 1.40%。实际焦距与光圈不同，二者都在原比赛规格区间内。

```bash
x4_guarded_python x4demoV1 x4jointmargin.py x4demoLumen0,x4demoLR,100,.95,.636,23.54,3.81,.0199
x4_guarded_python x4demoV2 x4glue.py x4demoLR x4demoPrism
x4_guarded_python x4demoV3 x4faceaudit.py x4demoPrism
x4_guarded_python x4demoV4 x4iso.py x4demoPrism 256
x4_guarded_python x4demoV5 x4glue.py flux x4demoPrism
x4_guarded_python x4demoV6 x4glassq.py x4demoPrism
x4_guarded_python x4demoV7 x4field.py x4demoPrism,61
```

[x4prism 独立复算](runs/x4prism_audit.json)与原分数绝对差约为 9.27 × 10⁻¹⁴。[121 场最大 RMS 半径](runs/x4prism_ray_audit.json)为 1.34475 µm，[非光阑最小通光余量](runs/x4prism_fixed_rim.json)约 15.20 µm。[61 场最低 20 lp/mm MTF](runs/x4prism_angles_61.json)为 0.92883，[无镀膜单程估算](runs/x4prism_fresnel.json)的最低平均透射率为 18.99%，最暗单条光线为 15.36%。

### 放开低铁玻璃的折射率

只在 Rubin 系列内换第 8 片时，能分离材料吸收和几何的作用，但把色散也固定住了。以 x4ruby0 为新起点，仍把第三片固定为 Rubin-grey，对其余七个位置各自建立约束二次规划，允许第八片选择不同实折射率与色散的透明玻璃。[首选换材](runs/x4cm1_choices.json)是 CDGM:H-ZK1。其投影几何的最小约束值为负，先应用真实材料的非线性几何修正，再把最佳候选送入高阶复光瞳优化。

[第八片预选表](runs/x4cm1s8.csv)的第一行由局部二次模型预测为 0.00300331，最终[真实 256 网格估计](runs/x4zircon0_wave.json)为 0.00301041。两者的差值说明局部二次近似更适合用来找邻域，正式分数仍须从原评测器读取。局部最低的两个候选都以改变第八片的实折射率为主要变化。

```bash
x4_guarded_python x4demoW1 x4adjoin.py rank x4demoRuby0 x4demoCM 1+2+4+5+6+7+8 230 .64 .0000013 9
x4_guarded_python x4demoW2 x4direct.py x4demoCM,x4demoCMA,all,0.64,10
x4_guarded_python x4demoW3 x4contact.py x4demoCMA0,x4demoZircon0,0.65,1,fine
```

### 高透光单灰 x4zircon

[x4zircon 原生处方](models/x4zircon.optiland.json) 已通过 [v2.1.0 正式本地验收](models/x4zircon.report.json)，得分 **0.003010412757247515**，较参考值 0.0038578179 降低约 21.97%。相较 x4lumen 再降低约 0.64%，最低平均体透射率从约 65.41% 升到 66.01%。[121 场检查](runs/x4zircon_ray_audit.json)的最大 RMS 半径为 1.3528 µm，最低单条光线体透射率为 56.18%。

选择不同折射率的第 8 片并重新平衡几何后，[所有实际界面的最小间隔](runs/x4zircon_face.json)为 48.12 µm，已明显脱离此前的亚微米间隙。但仍有两个需要说明的限制。第一，[非光阑通光余量](runs/x4zircon_fixed_rim.json)只有约 0.152 µm。第二，机械半径乘曲率的最大值为 0.99650，接近球冠极限。这一设计不能直接推断加工可行性。

```bash
x4_guarded_python x4demoW4 x4glue.py x4demoZircon0 x4demoZircon
x4_guarded_python x4demoW5 x4faceaudit.py x4demoZircon
x4_guarded_python x4demoW6 x4iso.py x4demoZircon 256
x4_guarded_python x4demoW7 x4glue.py flux x4demoZircon
x4_guarded_python x4demoW8 x4glassq.py x4demoZircon
x4_guarded_python x4demoW9 x4field.py x4demoZircon,61
```

[x4zircon 的独立复核](runs/x4zircon_audit.json)得到 0.003010412757363468。256、512 网格逐项 MTF 与冻结判分器相比误差不超过 1.16 × 10⁻¹¹。按[无镀膜单程估算](runs/x4zircon_fresnel.json)，最低瞳平均功率约为 18.91%，最暗单条光线约为 14.86%。

| 同频率额外复核 | 最低 20 lp/mm MTF，61 场 | 61 场平均平方损失 | 30° 蓝光 q > 1 面积 | 平方损失的边缘功率占比 |
|---|---:|---:|---:|---:|
| [x4zircon](runs/x4zircon_angles_61.json) | 0.92904 | 0.00289747 | [21.95%](runs/x4zircon_qedge.json) | [96.01%](runs/x4zircon_loss.json) |
| [x4prism](runs/x4prism_angles_61.json) | 0.92883 | 0.00295463 | [17.46%](runs/x4prism_qedge.json) | [96.35%](runs/x4prism_loss.json) |

x4zircon 比 x4lumen 的原四场与 61 场平均损失都低，但 61 场中的最小 20 lp/mm MTF 从约 0.92931 略降至 0.92904。优化均方目标并不保证每个场的每个分量都有改善。

### 再次优化第 6、8 片的玻璃组合

继续保留单灰并严格使用目录吸收。先从 x4zircon0 的 16 组可变位置筛选出[第 6、8 片联动](runs/x4crM_choices.json)，把 SUMITA:K-LaSFn22 和 CDGM:H-ZK1 换成 OHARA:S-LAH93 与 HIKARI:Q-SK52S。[直接应用局部几何投影](runs/x4crL0_direct.json)时约束最小值为负，重新求解不等式后再进入压缩复光瞳的迭代。到 [x4crystal0](runs/x4crystal0_wave.json) 处，全 256 网格估计已降到 0.0030040060，最低瞳平均体透射率为 66.11%。这一中间点仅作独立光学重算。

一次新的 [17 组位置搜索](runs/x4solM_choices.json)把实际材料候选按动态约束二次规划排序。首选方案只改动第 8 片，选用 CDGM:D-ZK3-25。这个判断依赖于前一轮对第 6 片的调整。在 x4ruby0 时较好的第 8 片是 CDGM:H-ZK1，若固定先前的玻璃组合便不会得到这条路径。

```bash
x4_guarded_python x4demoX1 x4adjoin.py rank x4demoZircon0 x4demoCM2 12+14+16+18+24+26+28+45+46+47+48+57+58+67+68+78 33 .645 .00000075 9
x4_guarded_python x4demoX2 x4direct.py x4demoCM2,x4demoCL2,all,0.645,11
x4_guarded_python x4demoX3 x4jointreal.py x4demoCL20,x4demoCrystal0,0.65,local
x4_guarded_python x4demoX4 x4adjoin.py rank x4demoCrystal0 x4demoSolM 12+14+16+18+24+26+28+45+46+47+48+57+58+67+68+78+56 38 .645 .0000005 10
x4_guarded_python x4demoX5 x4direct.py x4demoSolM,x4demoSolL,all,0.645,11
x4_guarded_python x4demoX6 x4jointreal.py x4demoSolL0,x4demoSolar0,0.65,local
```

### x4solar 通过原判分器

[这次单灰提交文件](models/x4solar.optiland.json)的[原生 v2.1.0 成绩](models/x4solar.report.json)为 **0.0029982115980191014**，较本轮公开参考值降低约 22.28%，较 x4zircon 再降低约 0.41%。[三色独立复算](runs/x4solar_iso_256.json)的最低瞳平均体透射率为 66.14%。固定几何和全部实折射率，把第 3 片换为 Rubin-clear 时，独立估计升至 0.00370522，最低平均体透射率为 94.11%。这项固定处方对照说明使用灰玻璃仍存在明显的光子损失。

[独立核验](runs/x4solar_audit.json)中，自相关分数与原判分的绝对差为 1.02 × 10⁻¹³，两级网格逐项 MTF 误差均小于 1.12 × 10⁻¹¹。逆追迹的最小透射角余弦为 0.50586，最大方向误差 1.77 × 10⁻¹⁴。[121 场几何复核](runs/x4solar_ray_audit.json)的最大 RMS 半径为 1.2814 µm，最低单光线体透射率为 56.30%。计入[无镀膜单程近似](runs/x4solar_fresnel.json)后，最低平均功率约为 18.78%，比 x4zircon 的 18.91% 略低。

设计的实际最小界面间隔为 51.27 µm。更紧的限制来自[非光阑最小通光余量](runs/x4solar_fixed_rim.json)约 0.152 µm 和[畸变余量](runs/x4solar0_distortion.json)约 0.000198 个百分点。中心厚度余量、后焦余量也仅约 0.060 µm。保留更多几何余量的设计另列。上述分数不能视为实际公差下的量产性能。

```bash
x4_guarded_python x4demoX7 x4glue.py x4demoSolar0 x4demoSolar
x4_guarded_python x4demoX8 x4faceaudit.py x4demoSolar
x4_guarded_python x4demoX9 x4iso.py x4demoSolar 256
x4_guarded_python x4demoX10 x4glue.py flux x4demoSolar
x4_guarded_python x4demoX11 x4glassq.py x4demoSolar
x4_guarded_python x4demoX12 x4field.py x4demoSolar,61
```

### 同材料大余量 x4haven

从 x4solar 的相同 8 种真实玻璃改用较宽几何余量。先把总长上限改为 79.988 mm，后焦和各片中心厚度的下限分别改为 12.006 和 2.006 mm，玻璃边厚下限改为 1.006 mm，空气间隔下限改为 0.030 mm。球冠限值收至 0.95，畸变限值收至 1.99% 左右。名义焦距和光圈调整到 23.54 mm、F/3.81。上述变动都处于原赛题规格内。

[x4haven 原生处方](models/x4haven.optiland.json)获得[合格分数 0.003045963783219883](models/x4haven.report.json)，较公开参考值降低 21.04%，较此前放大余量的 x4prism 再降低 0.86%。最低平均[体透射率](runs/x4haven_iso_256.json)为 66.58%，[无镀膜估计](runs/x4haven_fresnel.json)约 18.95%。[独立核验](runs/x4haven_audit.json)与原判分相差约 3.11 × 10⁻¹³，两级网格逐项 MTF 误差小于 7.8 × 10⁻¹²。

相较 x4solar，x4haven 的比赛损失上升 1.59%，但[121 场最大 RMS 半径](runs/x4haven_ray_audit.json)从 1.2814 降至 1.1425 µm，[非光阑的通光余量](runs/x4haven_fixed_rim.json)从约 0.152 升至 15.14 µm，[全视场扫描的畸变峰值](runs/x4solarR_distortion.json)由约 1.99980% 降至 1.99001%。实际最小空气间隙由 51.27 降至 44.14 µm，仍大于加强后的下限。这里扩大的是设计时强制保留的余量，实际每一项名义差值并非都增加。未做加工误差、温漂或装调误差的成品率推断。

```bash
x4_guarded_python x4demoY1 x4jointmargin.py x4demoSolar0,x4demoSolarR,100,.95,.650,23.54,3.81,.0199
x4_guarded_python x4demoY2 x4glue.py x4demoSolarR x4demoHaven
x4_guarded_python x4demoY3 x4faceaudit.py x4demoHaven
x4_guarded_python x4demoY4 x4iso.py x4demoHaven 256
x4_guarded_python x4demoY5 x4glue.py flux x4demoHaven
x4_guarded_python x4demoY6 x4glassq.py x4demoHaven
x4_guarded_python x4demoY7 x4field.py x4demoHaven,61
```

下表的独立复核等间隔取 61 个视场，每个视场用 256 网格以两方向计算。20 和 100 lp/mm 列给出该频率下最小的多色 MTF。两份处方的 20 lp/mm 最小值都出现在 30° 子午方向。

| 处方 | 20 lp/mm | 100 lp/mm | 61 场 20 lp/mm 均方损失 | 胶合面 q > 1，30° 蓝光瞳面积 | 四场目标损失中边缘功率占比 |
|---|---:|---:|---:|---:|---:|
| [x4solar](runs/x4solar_angles_61.json) | 0.92971 | 0.62472 | 0.00289166 | [22.16%](runs/x4solar_qedge.json) | [96.28%](runs/x4solar_loss.json) |
| [x4haven](runs/x4haven_angles_61.json) | 0.92928 | 0.62403 | 0.00293357 | [18.88%](runs/x4haven_qedge.json) | [96.86%](runs/x4haven_loss.json) |

最后一列专指原 4 视场、20 lp/mm 目标的前述分解。[x4solar](runs/x4solar_factor.json) 与 [x4haven](runs/x4haven_factor.json) 各自在五种等实折射率的 Rubin 玻璃对照中都以灰玻璃为优。x4solar 若把第三片改为 Rubin-bronze，固定几何的独立估计为 0.00320213，最低瞳平均体透射率为 68.20%。更高的体透射率与更小的 MTF 损失需要权衡。

```bash
x4_guarded_python x4demoY8 x4loss.py x4demoSolar x4demoHaven
x4_guarded_python x4demoY9 x4qedge.py x4demoSolar x4demoHaven
x4_guarded_python x4demoY10 x4factor.py x4demoSolar x4demoHaven
x4_guarded_python x4demoY11 x4mutual.py prices x4demoSolar0 x4demoSolar0 .65
x4_guarded_python x4demoY12 x4envelope.py x4demoSolar0 x4demoSolarR x4demoSolar .65
```

## 大范围换材的拉格朗日对偶筛选

基于 [x4solar0 的非负乘子复核](runs/x4solar0_prices.json)，固定焦距和名义光圈时，几何梯度范数约为 0.00298，去除活跃约束法向后的范数约为 6.5 × 10⁻¹⁰。三色体透射率下界此时未激活。进一步优化优先考虑离散玻璃跳变与焦距自由度。

[x4dualbound.py](x4dualbound.py) 把光学残差的高斯–牛顿模型写作

$$
P(d,v)=f+h_x^\top d+h_v^\top v+
\tfrac12 d^\top Kd+d^\top Lv+\tfrac12v^\top Rv,
\quad s+Ad+Bv\ge0 .
$$

这里 d 是几何步，v 是真实玻璃的三色折射参数和吸收参数变化。K 和 R 分别加入按坐标尺度加权的正定阻尼和光谱跳变代价。任取非负乘子 λ，消去 d 之后得到

$$
P_\lambda(v)=f+h_v^\top v+\tfrac12v^\top Rv
 -\lambda^\top(s+Bv)
 -\tfrac12 (h_x+Lv-A^\top\lambda)^\top K^{-1}(h_x+Lv-A^\top\lambda)
 \le \min_{d:\,s+Ad+Bv\ge0}P(d,v).
$$

对于双片换材，二次式分成两片各自的局部值与一个六维双线性相互作用项。先用基准点乘子筛选一遍全部候选。再在与活动面接近的少数约束上做非负坐标上升，每一步只提高对偶下界。通过两层筛选的每个候选重新解一次几何二次规划，允许活动集增减。此下界仅适用于当前点、指定阻尼的线性化问题，不排除被筛掉的玻璃组合在更大几何变动下有优势。

以 [x4solar0 为基准的一次搜索](runs/x4dbA_bound.json)保留第 3 片灰玻璃，允许其余七片中任选一或两片改变。每片可选 1,481 种有真实三色吸收记录、满足透明材料预筛的目录玻璃，扣除原材料后共有
\(7\times1480+21\times1480^2=46\,008\,760\)
个候选。初筛保留 2,598,634 个，坐标上升后只需再求解 4,080 个二次规划，最终有 326 个通过可行性、对偶间隙和目标阈值检查。这个计数是代理比较的组合数，绝非完整光线追迹次数。对未通过数值检查的候选不作最优性判断。

前 12 个按换材位置控制重复度的方案中，9 个能直接[恢复并以 256 网格重算](runs/x4daL_rank256.csv)。其中第 7、8 片改为 SUMITA:K-PSFn215 与 CDGM:H-LAK4L，在[进一步几何优化](runs/x4spark0_wave.json)后得到 0.00299282。另一个候选把第 2、8 片改为 OHARA:S-NBH53V 与 SUMITA:K-LaFK58，直接投影时球冠超界。改用[光谱延拓](runs/x4dbAL0_lift.json)与最终真实材料的[几何精修](runs/x4topaz0_wave.json)后，估计为 0.00299264。两种材料组合均保留了 66% 以上的最低瞳平均体透射率，均只作为优化中间点。

```bash
x4_guarded_python x4demoZ1 x4dualbound.py x4demoSolar0,x4demoDA
x4_guarded_python x4demoZ2 x4direct.py x4demoDA,x4demoDAL,all,.65,13
x4_guarded_python x4demoZ3 x4actual.py x4demoDAL,12
x4_guarded_python x4demoZ4 x4jointreal.py x4demoDAL5,x4demoSpark0,.65,local
x4_guarded_python x4demoZ5 x4couple.py tow x4demoDA x4demoDBL 0 .65
x4_guarded_python x4demoZ6 x4jointreal.py x4demoDBL0,x4demoTopaz0,.65,local
x4_guarded_python x4demoZ7 x4dualbound.py x4demoSpark0,x4demoDB,.0000009,.00000075,.65,.000000002,12,2
x4_guarded_python x4demoZ8 x4direct.py x4demoDB,x4demoDBD,0+1+2+5,.65,12
```

## 从几何乘子发现焦距改进方向

对任一外部规格参数 p，若局部最优分支光滑且满足约束资格条件，值函数 V 的一阶灵敏度满足

$$
\frac{dV}{dp}=\frac{\partial F}{\partial p}
  -\lambda^\top\frac{\partial g}{\partial p}.
$$

[x4envelope.py](x4envelope.py) 在 x4solar0 与 x4solarR 上分别计算焦距、名义 F 数、机械余量、球冠以及畸变等参数的局部导数，还用固定乘子下的中心差分核对焦距与 F 数的偏导。

1. [x4solar0 端](runs/x4solar_envelope.json)处于光滑区域，非负乘子拟合后几何驻点残差为 6.72 × 10⁻¹⁰。这里以真实曲率坐标求导，与上节光焦度归一化后的坐标系有别。焦距导数约为 −7.78 × 10⁻⁶ /mm，名义 F 数导数约为 +0.001382。继续固定最小焦距可能错过改善。保持最小 F 数在这个点附近则有局部依据。
2. [x4solarR 端](runs/x4corner_envelope.json)的两条通光半径几乎相等。若只保留半径最大者的法向，驻点残差达到约 8.62 × 10⁻⁵。[x4corner.py](x4corner.py) 针对正曲率把同一条件 \(c\max_j r_j\le b\) 另外展开为各个 \(c r_j\le b\)。展开保留原最大值条件，便于两个法向共同承担乘子。即使把初始近邻面都列入，原 x4solarR 的驻点残差仍有约 7.96 × 10⁻⁵，需要重新优化。
3. 原最大值模型两端斜率的梯形估计给出增量 51.94 × 10⁻⁶，实际 256 网格增量为 47.75 × 10⁻⁶。加入接近活动的两法向后，端点估算反而达到 54.76 × 10⁻⁶。跨越活动集切换后，仅凭两个端点的乘子无法准确分摊总变化。两种估算都把收紧球冠限制和增大 F 数列为主要代价。

[x4focal.py](x4focal.py) 将焦距及名义 F 数一并放回有界连续优化。采用旧光阑面合并后空出的两个坐标，以解析链式法则向前传播焦距与 F 数导数，计算真实几何和导出时恢复标准光学变量。以下都是未导出的估计值，保留原规格区间和 ≥65% 工程透光目标。

| 起点 | 优化结果 | 焦距，mm | 独立 256 网格估计 | 最低平均体透射率 |
|---|---|---:|---:|---:|
| x4topaz0 | [x4amber1](runs/x4amber1_wave.json) | 23.9601 | 0.00298912 | 65.97% |
| x4spark0 | [x4flare0](runs/x4flare0_wave.json) | 23.8255 | 0.00299033 | 66.15% |
| 从 x4spark0 更换第六片为 CDGM:H-ZLAF4LB | [x4steel0](runs/x4steel0_wave.json) | 23.7585 | 0.00298893 | 66.15% |
| x4steel0，加入两端通光法向 | [x4metal0](runs/x4metal0_wave.json) | 23.8190 | 0.00298873 | 66.13% |

第六片的变化来自对 x4spark0 做的[第二轮双片对偶筛选](runs/x4dbB_bound.json)。同样的 46,008,760 个材料变化，在此次阻尼与中心下只需复算 271 个约束二次规划，33 个通过最终筛选。实际上一片改动的第 1 号方案比同时改两片的第 0 号方案预计更透光，且局部模型相差约 3.1 × 10⁻⁸，因此优先保留第 1 号继续求解。这里仍须区分压缩求积预测与真实逐瞳估算。

```bash
x4_guarded_python x4demoZA x4envelope.py x4demoSolar0 x4demoSolarR x4demoCorner .65 split
x4_guarded_python x4demoZB x4focal.py x4demoTopaz0,x4demoAmber0,.65,full x4demoSpark0,x4demoFlare0,.65,full
x4_guarded_python x4demoZC x4focal.py x4demoDBD1,x4demoSteel0,.65,small
x4_guarded_python x4demoZD x4focal.py x4demoSteel0,x4demoMetal0,.65,small,split x4demoAmber0,x4demoAmber1,.65,small,split
```

### x4silver 的原生判分与独立复核

由 x4metal0 导出的 [x4silver](models/x4silver.optiland.json) 取得 [0.0029887264113905845](models/x4silver.report.json)，较 0.0038578179 降低 22.53%，较 x4solar 再降低 0.32%。[独立复算](runs/x4silver_audit.json)与原生结果的分数绝对差约 5.50 × 10⁻¹⁴，两层网格逐项 MTF 误差低于 1.14 × 10⁻¹¹。三色四场的[最低平均体透射率](runs/x4silver_iso_256.json)为 66.13%，[无镀膜估计](runs/x4silver_fresnel.json)约 18.07%。后者相较 x4solar 下降约 0.71 个百分点。

[61 场逐瞳重算](runs/x4silver_angles_61.json)在 20 lp/mm 上的最小 MTF 为 0.92991，平均平方损失为 0.00288271。[121 场最大几何 RMS 半径](runs/x4silver_ray_audit.json)为 1.3087 µm，比 x4solar 的 1.2814 µm 略高。胶合面 30° 蓝光中，[约 22.39% 的瞳面积](runs/x4silver_qedge.json)需要 q > 1 才能传播。[损失分解](runs/x4silver_loss.json)仍有 96.31% 来自未配对的瞳边能量。

该设计的[共同球面机械半径](runs/x4silver_face.json)由第三片前表面与第四片后表面的通光半径同时限定。两者只差约 1.12 × 10⁻¹⁰ mm。这里的数值只用于辨认多个活动法向。[保留焦距和光圈自由度的乘子拟合](runs/x4metal0_focalprice.json)给出 7.05 × 10⁻⁹ 的驻点残差，支持局部几何优化已收敛。实体加工时两个半径不会精确相等。

```bash
x4_guarded_python x4demoZE x4glue.py x4demoMetal0 x4demoSilver
x4_guarded_python x4demoZF x4faceaudit.py x4demoSilver
x4_guarded_python x4demoZG x4iso.py x4demoSilver 256
x4_guarded_python x4demoZH x4glue.py flux x4demoSilver
x4_guarded_python x4demoZI x4glassq.py x4demoSilver
x4_guarded_python x4demoZJ x4field.py x4demoSilver,61
x4_guarded_python x4demoZK x4loss.py x4demoSilver
x4_guarded_python x4demoZL x4qedge.py x4demoSilver
x4_guarded_python x4demoZM x4factor.py x4demoSilver
x4_guarded_python x4demoZN x4focalprice.py x4demoMetal0
```

### 保留两条球冠法向后重新进行离散投影

在新的焦距坐标上，若仍把共享球面半径当成光滑函数处理，[x4steel0 的邻域投影](runs/x4dbC_bound.json)给出的第一组候选需要尺度化几何步长 1.43，代理值低至 0.00294938。这样的步长会跨越多个活动面，未把它当作可实现成绩。改以 x4metal0 为中心，在局部二次规划中同时显式保留构成机械半径的各面约束，焦距与 F 数保持自由。

[下一次投影](runs/x4dbD_bound.json)选出的首组联合变化，把第六片从 CDGM:H-ZLAF4LB 换为 HOYA:TAFD45，第七片从 SUMITA:K-PSFn215 换回 OHARA:L-BBH1。该候选与初始处方相比，最佳的几何步包含增大约半毫米焦距的变化。直接投影前的约束值和[恢复可行性之后的结果](runs/x4ddL0_direct.json)差异很大。[重新释放几何后的 x4flare1](runs/x4flare1_wave.json)在焦距 24.3222 mm 时得到 0.0029830168，最低瞳平均体透射率约 65.97%。[加密到 10 × 12 阶压缩积分](runs/x4flare2_wave.json)后，全网格估计改变约 5.70 × 10⁻¹⁰。

接着[以 x4flare1 为中心再投影](runs/x4dbE_bound.json)，第 2、8 片组合又指向 OHARA:S-NBH53V 与 SUMITA:K-LaFK58。相同材料组合在 x4topaz0 上也曾占优，但此时第 6 片已经变为 HOYA:TAFD45，焦距也更长。把焦距固定在原位置的[沿谱延拓](runs/x4deK0_lift.json)只完成约 17.2% 的光谱位移。使用包括焦距变化的联合步则得到[可达到的真实材料](runs/x4deL_rank256.csv)，再经[非线性修正](runs/x4neon0_wave.json)走到焦距 24.4353 mm。该对照说明固定几何自由度可能使既有的材料替换方案难以继续。

```bash
x4_guarded_python x4demoZO x4dualbound.py x4demoSteel0,x4demoDC,.0000011,.000001,.65,.000000001,11,2,focal
x4_guarded_python x4demoZP x4dualbound.py x4demoMetal0,x4demoDD,.00000085,.00000075,.65,.000000002,11,2,corner
x4_guarded_python x4demoZQ x4direct.py x4demoDD,x4demoDDL,0+1+2+4+6+9+10,.65,12
x4_guarded_python x4demoZR x4actual.py x4demoDDL,11
x4_guarded_python x4demoZS x4focal.py x4demoDDL0,x4demoFlare1,.65,full,split
x4_guarded_python x4demoZT x4focal.py x4demoFlare1,x4demoFlare2,.65,tight,split
x4_guarded_python x4demoZU x4dualbound.py x4demoFlare1,x4demoDE,.0000008,.00000065,.65,.000000001,10,2,corner
x4_guarded_python x4demoZV x4couple.py tow x4demoDE x4demoDEK 0 .65
x4_guarded_python x4demoZW x4direct.py x4demoDE,x4demoDEL,0+1+3+5+6+9,.65,14
x4_guarded_python x4demoZX x4actual.py x4demoDEL,10
x4_guarded_python x4demoZY x4focal.py x4demoDEL0,x4demoNeon0,.65,full,split
```

### x4neon 的实际成绩和通光量

[x4neon 原生文件](models/x4neon.optiland.json)获[正式本地分数 0.002977351328883108](models/x4neon.report.json)，较本轮公开参考降低 22.82%，较 x4silver 再降约 0.38%。[原生判分与独立重算](runs/x4neon_audit.json)的分数差约 1.20 × 10⁻¹³，两级网格最大的逐项 MTF 差异低于 1.25 × 10⁻¹¹。最低平均[体透射率](runs/x4neon_iso_256.json)为 65.98%，[无镀膜单程估计](runs/x4neon_fresnel.json)约 17.64%。

[121 场最大 RMS 半径](runs/x4neon_ray_audit.json)约为 1.3653 µm，比 x4silver 略高。设计的名义焦距约 24.4353 mm，F/3.800002。最小实际表面间隔 11.57 µm，[非光阑最小通光余量](runs/x4neon_fixed_rim.json)约 0.154 µm。[全场畸变峰值](runs/x4neon0_distortion.json)约为 1.99984%。

```bash
x4_guarded_python x4demoNA x4glue.py x4demoNeon0 x4demoNeon
x4_guarded_python x4demoNB x4faceaudit.py x4demoNeon
x4_guarded_python x4demoNC x4iso.py x4demoNeon 256
x4_guarded_python x4demoND x4glue.py flux x4demoNeon
x4_guarded_python x4demoNE x4glassq.py x4demoNeon
x4_guarded_python x4demoNF x4field.py x4demoNeon,61
```

## 固定实际装调参数的小扰动检查

[x4sensitivity.py](x4sensitivity.py) 对 15 个实际界面的曲率给出 ±100 ppm 相对扰动，对 15 个轴向步长分别给出 ±2 µm 扰动，对共享光阑半径给出 ±0.5 µm 扰动。范围用于构造内部对照，不是供应商公差。使用 31 维扰乱 Sobol 序列，种子 27391，取 64 点并逐个加入反向点，同一组方向应用于每个设计。固定原非光阑各面的半径、目录玻璃和波长。装调后不补偿焦点或调整其他间距。对每一个样本都从带扰动的物理表面重新求近轴焦距、名义光圈，检查厚度、边厚、间隔、球冠、总长和后焦。采样 31 个视场的三色瞳面通光，以每 0.25° 的主光线测畸变。

下表给出 128 个扰动方向中通过各组检查的个数。各列分别统计，最后一列才要求同时通过。通光列包括两轴正负瞳边、额外瞳内和边缘点，[原处方全瞳复核](runs/x4_spherical_confirmations.csv)仍单独保留。

| 处方 | 厚度、边厚、间隔、球冠 | 后焦和总长 | 焦距和 F 数 | 通光 | 畸变 | 全部 |
|---|---:|---:|---:|---:|---:|---:|
| [x4solar](runs/x4solar_sensitivity.json) | 0 | 28 | 61 | 11 | 64 | 0 |
| [x4haven](runs/x4haven_sensitivity.json) | 128 | 126 | 126 | 128 | 79 | 76 |
| [x4silver](runs/x4silver_sensitivity.json) | 0 | 28 | 64 | 11 | 65 | 0 |

x4haven 与 x4solar 使用完全相同的材料，放大余量后已有明显改善。x4haven 的主要失效来自极限 2% 左右的畸变，少数则是总长、后焦或名义规格。这个测试的 128 个方向成对相关，未建模表面面形误差、偏心、倾斜、热变化、胶层、装调补偿等因素。通过个数不代表量产成品率，也不表明所有连续扰动都安全。上述结果只用于诊断与选型，不替代原生的资格判定或评分。

```bash
x4_guarded_python x4demoOA x4sensitivity.py x4demoSolar x4demoHaven x4demoSilver
```

### x4laser 的成绩与局部离散投影范围

[进一步的单片和双片投影](runs/x4dbF_bound.json)中，首选是把第 4 片和第 6 片改为 HIKARI:E-FK01 与 HIKARI:J-LASFH21。这一组合在保留光圈和焦距自由度的[真实材料修正](runs/x4laser0_wave.json)后给出最低瞳平均体透射率 65.85%。[只改第四片的对照](runs/x4laser1_wave.json)估计为 0.00297346，透光值为 65.97%。

[x4laser 原生处方](models/x4laser.optiland.json)获[合格分数 0.002973221885828649](models/x4laser.report.json)。[512 网格](runs/x4laser_512.json)按原目标逐瞳独立重算为 0.002982571182836518。两网格在[本地逐项核验](runs/x4laser_audit.json)中与冻结原版的 MTF 差异不超过 1.24 × 10⁻¹¹。[61 场检查](runs/x4laser_angles_61.json)在 20 lp/mm 的最小 MTF 为 0.93006，平均平方损失为 0.00285408，100 lp/mm 的最小 MTF 为 0.62459。[121 场几何 RMS 半径最大值](runs/x4laser_ray_audit.json)约 1.338 µm。最低瞳平均[无镀膜功率估计](runs/x4laser_fresnel.json)约为 17.61%。x4laser 的第 7、8 片之间存在[约 0.313 µm 的最小间隙](runs/x4laser_face.json)，不能忽略装调和加工公差。

为定量检查离散局部搜索是否已接近极限，在 x4laser0 处保持第 3 片 Rubin-grey，按上述 1,481 种透明候选的集合，用 γ=1.2 × 10⁻⁶、光谱阻尼 8 × 10⁻⁷、透光下限 65% [重做双片全枚举](runs/x4certG_bound.json)。初始乘子排除 45,491,506 组，非负坐标上升再排除 517,110 组，最后 144 组由投影几何的约束二次规划给出对偶下界。三组中相对基准的最小下界增量依次为 1.003 × 10⁻⁹、1.077 × 10⁻⁹ 与 8.97 × 10⁻⁷。这里以浮点运算逐组验证局部模型的下界，未用区间算术，也没有对非线性实体设计给出全局证明。

```bash
x4_guarded_python x4demoOB x4dualbound.py x4demoNeon0,x4demoDF,.0000012,.0000008,.65,.000000001,10,2,corner
x4_guarded_python x4demoOC x4direct.py x4demoDF,x4demoDFL,0+1+2+4+8,.65,13
x4_guarded_python x4demoOD x4focal.py x4demoDFL0,x4demoLaser0,.65,small,split x4demoDFL1,x4demoLaser1,.65,small,split
x4_guarded_python x4demoOE x4glue.py x4demoLaser0 x4demoLaser
x4_guarded_python x4demoOF x4faceaudit.py x4demoLaser
x4_guarded_python x4demoOG x4iso.py x4demoLaser 256
x4_guarded_python x4demoOH x4glue.py flux x4demoLaser
x4_guarded_python x4demoOI x4glassq.py x4demoLaser
x4_guarded_python x4demoOJ x4field.py x4demoLaser,61
x4_guarded_python x4demoOK x4dualbound.py x4demoLaser0,x4demoG,.0000012,.0000008,.65,.000000001,9,2,corner
```

## 单灰高通量的抗扰设计 x4haven2

针对 x4haven 对畸变扰动较敏感的结果，取 x4neon 使用的 8 种实际玻璃，先将内部名义畸变限值调至 1.84%，名义 F 数下限提高到 3.82，球冠限制为 0.95。保证每片中心、边缘厚度和后焦各至少多留 10.8 µm，总长至少少用 21.6 µm，内部间隙暂取 54 µm。[初次几何优化](runs/x4neonR_wave.json)的 256 网格估计约为 0.00310619。把名义焦距调整范围限定在 23.58 至 24.42 mm 后，[x4safeR](runs/x4safeR_wave.json) 的独立估计为 0.00310219，训练用 128 个扰动方向[全部通过](runs/x4safeR_preview.json)。

该版本的[几何乘子](runs/x4safeR_focalprice.json)揭示了空气间隙和一般轴向厚度的不同代价。于是使用 [x4margintrade.py](x4margintrade.py)，在中心、边缘、后焦、总长及名义规格余量上保留原有要求，将空气间隙下限调整至 21 µm，减小非光阑表面额外预留半径。重新优化后的 [x4reservoirR](runs/x4reservoirR_wave.json) 仍[通过全部 128 个开发样本](runs/x4reservoirR_preview.json)，这部分结果用于选取设计。

由这一优化端点导出的 [x4haven2 原生处方](models/x4haven2.optiland.json)已获 [v2.1.0 资格，分数 0.0030755089867998435](models/x4haven2.report.json)。较本轮公开参考值降低 20.28%，较 x4laser 损失增加 3.44%。[最低平均体透射率](runs/x4haven2_iso_256.json)约 66.45%，[无镀膜单程估计](runs/x4haven2_fresnel.json)约 17.81%。[实际最小间隙](runs/x4haven2_audit.json)为 36.18 µm，[非光阑最小通光余量](runs/x4haven2_fixed_rim.json)为 10.70 µm，[最大几何 RMS 半径](runs/x4haven2_ray_audit.json)约 1.257 µm。[61 场 20 lp/mm 最小 MTF](runs/x4haven2_angles_61.json)为 0.92856。原版分数与独立重算之差约 8.39 × 10⁻¹⁴。

在设计确定后，将扰乱种子改为 22037，重新取 256 个样本及其反向点，形成新的 512 个验证方向，保持同一组扰动范围和检查项目。结果如下。

| 候选 | 合并检查通过数，满分 512 | 样本中最小通光余量，µm |
|---|---:|---:|
| [x4solar](runs/x4solar_holdout.json) | 0 | −6.49 |
| [x4silver](runs/x4silver_holdout.json) | 0 | −6.53 |
| [x4neon](runs/x4neon_holdout.json) | 0 | −6.60 |
| [x4laser](runs/x4laser_holdout.json) | 0 | −6.61 |
| [x4haven](runs/x4haven_holdout.json) | 298 | 11.61 |
| [x4haven2](runs/x4haven2_holdout.json) | 512 | 6.78 |

x4haven2 在新的方向集上，畸变绝对值最大为 1.9615%，最小平均体透射率约为 66.42%。四场几何 RMS 半径最大值的中位数约 2.03 µm，最坏 5.89 µm。通过上表几何检查并不保证成像质量维持名义值。每个扰动方向的检查结果均保存在[对应逐行记录](runs/x4haven2_holdout.csv)，未把这项试验并入比赛目标。

```bash
x4_guarded_python x4demoOL x4jointmargin.py x4demoNeon0,x4demoNeonR,180,.95,.65,24.39,3.82,.0184,split
x4_guarded_python x4demoOM x4focal.py x4demoNeonR,x4demoSafeR,.65,full,split
x4_guarded_python x4demoON x4glue.py test x4demoSafeR
x4_guarded_python x4demoOO x4sensitivity.py preview x4demoSafeR
x4_guarded_python x4demoOP x4margintrade.py x4demoSafeR,x4demoReservoirR,70,180,.0184,.95,.65
x4_guarded_python x4demoOQ x4glue.py test x4demoReservoirR
x4_guarded_python x4demoOR x4sensitivity.py preview x4demoReservoirR
x4_guarded_python x4demoOS x4focalprice.py x4demoSafeR x4demoReservoirR
x4_guarded_python x4demoOT x4glue.py x4demoReservoirR x4demoHaven2
x4_guarded_python x4demoOU x4faceaudit.py x4demoHaven2
x4_guarded_python x4demoOV x4iso.py x4demoHaven2 256
x4_guarded_python x4demoOW x4glue.py flux x4demoHaven2
x4_guarded_python x4demoOX x4glassq.py x4demoHaven2
x4_guarded_python x4demoOY x4field.py x4demoHaven2,61
x4_guarded_python x4demoOZ x4sensitivity.py validation x4demoSolar x4demoHaven x4demoSilver x4demoNeon x4demoLaser x4demoHaven2
```

## 将 256、512 两套频率采样一起检查

原评分仍按 256 网格及官方规定的收敛检查判定。为减少把离散网格差异误认为实质改进的风险，下一阶段的内部工程目标是把原分数和按原公式重算的 512 网格结果同时压到 0.00295 以下。[机器核验表](runs/x4_spherical_confirmations.csv)附两套结果及目标判断。该目标没有改变挑战赛的官方评分方式。

先把内部球冠限制从 0.9965 改到 0.9997，其余安全要求保持。经[同材料几何修正](runs/x4cap0_wave.json)，x4cap0 的 256 网格估计为 0.00297054637，最低平均体透射率 65.81%。[球面和通光预检](runs/x4cap0test_face.json)给出曲率绝对值与镜片机械半径乘积的最大值为 0.999696，最小实际表面间隙约 0.313 µm。在 16、32、64 环上，[独立几何 RMS 积分](runs/x4cap0_rms_grid.json)的相对变化小于 3.1 × 10⁻¹²。球面边缘非常陡，不能据此推断加工可行性。

以 x4cap0 为中心重复投影，仍用非负对偶下界筛选。三片改动的候选由三项单片代价、三项两片交互以及常数构成，因而可以分块计算。三片换材试验在给定邻域内枚举，未覆盖全目录所有三元组。

| 模型 | 被筛组合数 | 单次乘子筛后 | 需重新解二次规划 | 最终发现更优局部候选 |
|---|---:|---:|---:|---:|
| [一、二片全枚举](runs/x4dbH_bound.json)，γ=6.5 × 10⁻⁷ | 46,008,760 | 1,049,033 | 377 | 0 |
| [减小阻尼](runs/x4dbI_bound.json)，γ=2 × 10⁻⁷ | 46,008,760 | 2,308,874 | 863 | 0 |
| [每个位置 55 个近邻，变 3 片](runs/x4triA_bound.json) | 5,823,125 | 384,581 | 2,529 | 0 |
| [每处 64 个原点及松弛点混合近邻，变 3 片](runs/x4triB_bound.json) | 9,175,040 | 914,956 | 1,452 | 0 |

第二行中，有三个原始二次规划的数值误差没有达到筛选精度，未把其原始解纳入候选。分别保存的非负对偶下界仍高于该局部模型的改进阈值。以上结论的作用是说明要重新寻找别的材料与结构区域。

```bash
x4_guarded_python x4demoPA x4focal.py x4demoLaser0,x4demoCap0,.65,small,split,.9997
x4_guarded_python x4demoPB x4glue.py test x4demoCap0
x4_guarded_python x4demoPC x4dualbound.py x4demoCap0,x4demoDH,.00000065,.0000004,.65,.000000001,9,2,corner
x4_guarded_python x4demoPD x4dualbound.py x4demoCap0,x4demoDI,.00000020,.00000015,.65,.000000001,9,2,corner
x4_guarded_python x4demoPE x4dualbound.py x4demoCap0,x4demoTriA,.00000075,.00000045,.65,.000000001,10,2,corner,55,near
x4_guarded_python x4demoPF x4relax.py x4demoCap0,x4demoElastic,3,.65,fast
x4_guarded_python x4demoPG x4relax.py x4demoCap0,x4demoElasticB,3,.62,wide
x4_guarded_python x4demoPH x4dualbound.py x4demoCap0,x4demoTriB,.0000008,.00000075,.65,.000000001,12,2,corner,64,x4demoElasticB
```

## x4pulse 的变焦距单灰谱搜索

由 [x4cap0 的快速松弛](runs/x4elastic_relax.json)和[更高阶松弛](runs/x4elasticB_relax.json)重启材料搜索。两者固定第 3 片，其他 7 片的色散坐标位于真实光谱点的凸包中，三线体吸收暂时沿用起点。两者在 8 × 10 模型上分别得到 0.00289283517 和 0.00289277468。这两个数只用于指示可探索的区域，不能提交，也不保证严格界定离散问题。

把[第一组连续光谱投影成 16 个目录组合](runs/x4spinA_menu.json)后，[一次性切换并校正几何](runs/x4spinTry.log)只得到 1 个可用端点。因而对第 0 组等候选改用[分阶段材料过渡](runs/x4spT0_bridge.json)，先走 13%，每步同步更新折射率、吸收、几何和名义焦距。使约束恢复失败的步长在下一次尝试前缩短。只有走完全部材料路径并恢复真实目录参数的结果才能进入下一轮筛选。

| 端点 | 进入该端点的改动 | 256 网格独立估计 | 最低瞳平均体透射率 |
|---|---|---:|---:|
| [x4spin0](runs/x4spin0_wave.json) | 第一组材料投影 | 0.00297264931 | 65.18% |
| [x4plasma0](runs/x4plasma0_wave.json) | [第 1、2 片联合改为 SUMITA:K-LaK18 与 HIKARI:E-SF5](runs/x4dbSpin_bound.json) | 0.00296206539 | 65.40% |
| [x4halo0](runs/x4halo0_wave.json) | [第 2、6 片改为 HOYA:M-FD80 与 SUMITA:K-LaFK58](runs/x4dbPlasma_bound.json) | 0.00295477336 | 65.54% |
| [x4pulse0](runs/x4pulse0_wave.json) | [第 7、8 片改为 OHARA:L-BBH1 与 SCHOTT:LITHOSIL-Q](runs/x4dbHalo_bound.json) | 0.00295113205 | 66.15% |
| [x4pulse1](runs/x4pulse1_wave.json) | 从 x4halo0 只改第 7 片为 SUMITA:K-PSFn173 | 0.00295238334 | 65.46% |

[x4pulse 原生处方](models/x4pulse.optiland.json)由 x4pulse0 导出，[冻结 v2.1.0 本机评分](models/x4pulse.report.json)合格，结果为 **0.002951132048366679**。[独立自相关](runs/x4pulse_audit.json)在 256 与 512 网格的各 MTF 分量与原版相差均小于 8.1 × 10⁻¹²。[512 网格](runs/x4pulse_512.json)按同一目标重算结果为 **0.002960607895**。名义焦距为 23.65683055 mm，F 数为 3.800002，最小真实空气间隙为 24.48 µm。曲率绝对值与机械半径乘积的最大值为 0.99969574。[最小瞳平均体透射率](runs/x4pulse_iso_256.json)约 66.15%，[无镀膜单程近似](runs/x4pulse_fresnel.json)约 21.26%。

按[四场的 16、32、64 环积分](runs/x4pulse0_rms_grid.json)，几何 RMS 半径最大 1.19391 µm，环数翻倍时最大相对变化约 6.03 × 10⁻¹³。[121 场独立检查](runs/x4pulse_ray_audit.json)最大 RMS 半径为 1.30565 µm。另外对 [61 场](runs/x4pulse_angles_61.json)检查 20 lp/mm，最小 MTF 为 0.931524，平均平方损失为 0.002857108，100 lp/mm 最小 MTF 为 0.630879。[分项损失](runs/x4pulse_loss.json)中，按平均 MTF 缺损计，未配对瞳面功率约占 96.58%，配对的振幅差约占 0.12%，相位差约占 3.29%。[481 场额外光线](runs/x4pulse_fixed_rim.json)显示最小非光阑通光余量只有 0.1511 µm。[极值检查](runs/x4pulse0_distortion.json)得到最大畸变 1.99983756%。前述[512 个扰动验证方向](runs/x4pulse_holdout.json)均至少有一项不合格。名义分数的提高没有消除装调敏感性。

```bash
x4_guarded_python x4demoQA x4spectral.py menu x4demoElastic x4demoSpinA .65 16
x4_guarded_python x4demoQB x4direct.py x4demoSpinA,x4demoSpL,all,.65,13
x4_guarded_python x4demoQC x4bridge.py x4demoSpinA,x4demoSpT,0+9+6,.65,.13,86
x4_guarded_python x4demoQD x4focal.py x4demoSpT0,x4demoSpin0,.65,small,split x4demoSpT9,x4demoSpin9,.65,small,split
x4_guarded_python x4demoQE x4dualbound.py x4demoSpin0,x4demoDbSpin,.0000007,.0000005,.65,.000000002,11,2,corner
x4_guarded_python x4demoQF x4bridge.py x4demoDbSpin,x4demoDbS,0+2+4+6,.65,.25,64
x4_guarded_python x4demoQG x4actual.py x4demoDbS,7
x4_guarded_python x4demoQH x4focal.py x4demoDbS0,x4demoPlasma0,.65,small,split
x4_guarded_python x4demoQI x4dualbound.py x4demoPlasma0,x4demoDbPlasma,.00000075,.0000005,.65,.000000002,12,2,corner
x4_guarded_python x4demoQJ x4bridge.py x4demoDbPlasma,x4demoDbP,0+2+4+6+11,.65,.22,62
x4_guarded_python x4demoQK x4actual.py x4demoDbP,12
x4_guarded_python x4demoQL x4focal.py x4demoDbP0,x4demoHalo0,.65,small,split
x4_guarded_python x4demoQM x4dualbound.py x4demoHalo0,x4demoDbHalo,.00000075,.00000045,.65,.000000002,11,2,corner
x4_guarded_python x4demoQN x4bridge.py x4demoDbHalo,x4demoDbHh,0+1+3+5+7,.65,.23,65
x4_guarded_python x4demoQO x4actual.py x4demoDbHh,9
x4_guarded_python x4demoQP x4focal.py x4demoDbHh0,x4demoPulse0,.65,small,split x4demoDbHh1,x4demoPulse1,.65,small,split
x4_guarded_python x4demoQQ x4glue.py x4demoPulse0 x4demoPulse
x4_guarded_python x4demoQR x4faceaudit.py x4demoPulse
x4_guarded_python x4demoQS x4iso.py x4demoPulse 256
x4_guarded_python x4demoQT x4glue.py flux x4demoPulse
x4_guarded_python x4demoQU x4glassq.py x4demoPulse
x4_guarded_python x4demoQV x4field.py x4demoPulse,61
x4_guarded_python x4demoQW x4loss.py x4demoPulse
x4_guarded_python x4demoQX x4qedge.py x4demoPulse
x4_guarded_python x4demoQY x4sensitivity.py validation x4demoPulse
```

### 顺序条件投影与第 8 片对照

[x4relieve.py](x4relieve.py)在决定任意一个玻璃时，令其他尚未决定的玻璃在三维色散凸包内移动。固定要检验的新玻璃六维坐标，包括三线吸收，对几何、名义焦距和其余色散求带不等式的局部二次规划。下一轮先处理“最难决定”的位置，即各处最小预测代价中最大的一个，重新线性化后继续。每个阶段的未决定玻璃只对色散使用凸包，吸收保持锚点。局部光谱预测不作真实成绩。

- [固定顺序 7162485](runs/x4orderA.log)在第 4 片无法完成过渡。[顺序 4562187](runs/x4orderB_commit.json)可完成，最终 256 网格独立估计为 0.00302108745。
- [按难度动态确定](runs/x4orderC_commit.json)时得到 4、2、7、6、1、5、8 的顺序，独立估计为 0.00296805191。[再作几何修正](runs/x4orbit0_wave.json)得到 0.00296659593。
- [x4pairfree.py](x4pairfree.py)将第 2 与第 4 片配对，在其余 5 片仍可补偿时，筛查去重后的 [2,108,304 种组合](runs/x4condA_pair.json)。按对偶预测前 780 组解条件二次规划，属启发式截断。[第 0 组](runs/x4condStep0_step.json)和[第 1 组](runs/x4condStep1_step.json)在其余色散尚松弛时，模型估计分别为 0.00294449 和 0.00294506。逐步选到所有真实玻璃后，分别得到 [0.00295513573](runs/x4orderD_commit.json) 与 [0.00296012435](runs/x4orderE_commit.json)。即便松弛模型接近目标，实际可实现值仍有差距。
- 把 x4pulse1 的第 8 片由 Rubin-lowiron 改成三线实折射率完全相同的 Rubin-clear，[固定几何估计](runs/x4pulseC_release.json)为 0.00295015330。[8 × 10 修正](runs/x4pulseC1_wave.json)与[10 × 12 修正](runs/x4pulseC2_wave.json)的独立重算分别为 0.00295014966 和 0.00295014944，最低平均透射率约 61.59%。[8 × 10 乘子诊断](runs/x4pulseC1_focalprice.json)中，约束几何的一阶残差约为 9.97 × 10⁻¹⁰。此处考察 60% 透光下限，并保留 65% 以上的 x4pulse 作为高通量基准。

```bash
x4_guarded_python x4demoRA x4relieve.py x4demoElasticB,x4demoOrderB,4562187,light,.65,0,220,.0000007
x4_guarded_python x4demoRB x4relieve.py x4demoElasticB,x4demoOrderC,9999999,light,.65,0,130,.0000008
x4_guarded_python x4demoRC x4focal.py x4demoOrderC,x4demoOrbit0,.65,small,split
x4_guarded_python x4demoRD x4pairfree.py select x4demoElasticB 24 x4demoCondA .65 .00000075 780 16
x4_guarded_python x4demoRE x4pairfree.py stage x4demoCondA x4demoCondStep 0+1+2 light .65
x4_guarded_python x4demoRF x4relieve.py x4demoCondStep0,x4demoOrderD,99999,light,.65,0,130,.0000008
x4_guarded_python x4demoRG x4relieve.py x4demoCondStep1,x4demoOrderE,99999,light,.65,0,130,.0000008
x4_guarded_python x4demoRH x4clear.py x4demoPulse1 x4demoPulseC
x4_guarded_python x4demoRI x4focal.py x4demoPulseC,x4demoPulseC1,.60,small,split
x4_guarded_python x4demoRJ x4focal.py x4demoPulseC1,x4demoPulseC2,.60,tight,split
x4_guarded_python x4demoRK x4focalprice.py x4demoPulse0,.65 x4demoPulseC1,.60
```


### 以 GPU 检查全部三片材料组合

在 x4pulse0 附近，[65% 下限的双片搜索](runs/x4dbPulse_bound.json)只剩近乎等价的 HOYA:MP-FD80。[79 邻域内三片搜索](runs/x4triC_bound.json)考察 17,256,365 组，未发现更优提案。为检查邻域之外是否存在协同换材，保留第 3 片为 Rubin-grey，每个其余位置在前述光谱已知、强吸收项排除后的 1,481 个材料中剔除原材料，选 3 个不同位置实际变更。每个固定起点有 35 × 1,480³ = 113,462,720,000 组。这是该筛选集合中的全枚举，未覆盖四片及更多同时更换、其他结构或其他光学盆地。

[x4ternary.py](x4ternary.py)按当前名义几何求带阻尼的局部二次模型。非负乘子下界是常数、三项单片代价与三项成对交互之和。对偶松弛量按相应 Gram 对角线归一化到单位长度。若归一化乘子为 u，松弛量为 r，则沿第 i 维的非负坐标上升增量为 δ = max(−uᵢ,−rᵢ)，下界增量为 −δ(rᵢ+δ/2)。[x4terngpu.py](x4terngpu.py)在 NVIDIA RTX PRO 4500 Blackwell 上使用 FP64，先筛除已经高于改善门槛的组，再作受约束的逐坐标上升。保留 10⁻¹³ 的数值保护带，逐槽记录的是三元组索引。回到 CPU 后对余下组重新从初始乘子作 8 轮全活动行上升，最后求解剩余的原几何二次规划并复查对偶间隙。所有下界都针对该局部模型，不能作为真实成像性能下界。

在 [42 个邻近玻璃的校验算例](runs/x4gpuTest_gpu.json)上，GPU 共检查 2,593,080 组并保留 373 组。[CPU 逐组校验](runs/x4gpuConfirm.log)确认每个槽位组的保留索引完全相同。GPU 短批次使用共用进程锁、功耗和温度保护以及 15% 目标占空比。占空比表示在设备计算和空闲之间安排的时间比例，整机实际利用率还包括其他任务。前两次完整筛查用 5 个独立批次完成，记录的 GPU 温度最高 48 °C。

| 局部模型 | 几何与光谱阻尼 | 需改善量 | GPU 保留组 | 几何重解 | 预测合格组 |
|---|---|---:|---:|---:|---:|
| [x4pulse0](runs/x4dbTernA_bound.json) | 3.8 × 10⁻⁷，2.0 × 10⁻⁷ | 1.25 × 10⁻⁶ | 17,774 | 557 | 0 |
| [x4pulseC1](runs/x4dbTernB_bound.json) | 1.8 × 10⁻⁷，1.0 × 10⁻⁷ | 0.5 × 10⁻⁶ | 89,147 | 3,409 | 7 |

第二行有 1 组原始几何解未达数值标准，其对偶下界仍高于改善门槛。按每种换片位置最多保留 3 组，对 5 个候选沿材料路径作非线性修正。[真实目录和 256 网格独立估计](runs/x4ternB_rank256.csv)最低为 0.00295999852，未超过 x4pulse。线性化的低分候选在真实过渡后可出现反向变化。

下例中 G 指向可加载 CuPy 和 CUDA 的 Python，GPU 进程与主进程共享同一个 OPTILAND_GPU_LOCK 路径，若均未设置则由 guard.py 选择相同默认路径。不同机器上如批次未完成，可重新运行该行，从保存的槽位继续。

```bash
function x4_guarded_gpu() {
    DEVICE_RMS=gpu RMS_TIMEOUT=58 RMS_DUTY=.15 NVIDIA_TF32_OVERRIDE=0 \
       "$G" ../Optiland-Doublet/guard.py "$@"
}
x4_guarded_python x4demoSA x4ternary.py prepare x4demoPulse0 x4demoGpuTest .0000004 .00000025 .60 -.00000015 42
x4_guarded_gpu x4demoSB x4terngpu.py x4demoGpuTest 0 35 12 1 60
x4_guarded_python x4demoSC x4ternary.py verify x4demoGpuTest
x4_guarded_python x4demoSD x4ternary.py prepare x4demoPulse0 x4demoGpuA .00000038 .0000002 .60 .00000125 1480
x4_guarded_gpu x4demoSE x4terngpu.py x4demoGpuA 0 6 12 1 55
x4_guarded_gpu x4demoSF x4terngpu.py x4demoGpuA 6 23 14 1 55
x4_guarded_gpu x4demoSG x4terngpu.py x4demoGpuA 23 35 14 1 55
x4_guarded_python x4demoSH x4ternary.py finish x4demoGpuA x4demoTernA
x4_guarded_python x4demoSI x4ternary.py prepare x4demoPulseC1 x4demoGpuB .00000018 .0000001 .60 .0000005 1480
x4_guarded_gpu x4demoSJ x4terngpu.py x4demoGpuB 0 18 16 1 50
x4_guarded_gpu x4demoSK x4terngpu.py x4demoGpuB 18 35 16 2 55
x4_guarded_python x4demoSL x4ternary.py finish x4demoGpuB x4demoTernB
x4_guarded_python x4demoSM x4bridge.py x4demoTernB,x4demoTb,0+2+1+4+3,.60,.18,76
x4_guarded_python x4demoSN x4actual.py x4demoTb,5
```

### 近似曲率的影响

[x4pulse0 上继续减小阻尼](runs/x4dbTernC_bound.json)，几何与光谱分别取 10⁻⁷ 和 8 × 10⁻⁸，要求模型改善至少 5 × 10⁻⁷。GPU 保留 18,815 组，CPU 需重解 3,829 组，没有保留下可用的三片提案。此结果只说明这组局部模型中未找到符合这些要求的变化。

为检查 Gauss–Newton 近似的影响，[x4geodesic.py](x4geodesic.py)先按当前近似模型求非负乘子 μ，再对固定 μ 的拉格朗日函数梯度求中心差分。固定第 3 片，保留其他 7 片的真实光谱变化和全部几何自由度。在 x4pulseC1 上，[该差分 Hessian](runs/x4geoA_curvature.json)与其转置的相对范数差约 5.74 × 10⁻⁷。几何块有负特征值，约束切空间上的最小特征值为数值零，对应重复坐标。下一个为 1.09 × 10⁻⁵。

用上述 Hessian 减去相同 6 × 7 阶数的 Gauss–Newton Hessian，把差额的 83% 加回 8 × 10 模型。令 B 由正乘子对应的约束导数归一化得到，额外加入 ρ BᵀB，使几何块在阻尼后正定。切空间上的二次型不变，接触释放的代价则会改变。另外对每片玻璃位移向量 m 加入 5 × 10⁻⁵ ‖m‖⁴ 以限制远距离外推。[这一轮的三片目录枚举](runs/x4dbCurve_bound.json)经 GPU 保留 1,457,735 组，CPU 追加对偶上升后全部高于改善门槛。本轮启用每组启发式重解上限，实际没有任何组到达该截断步骤。

```bash
x4_guarded_python x4demoTA x4ternary.py prepare x4demoPulse0 x4demoGpuC .00000010 .00000008 .60 .0000005 1480
x4_guarded_gpu x4demoTB x4terngpu.py x4demoGpuC 0 16 16 2 55
x4_guarded_gpu x4demoTC x4terngpu.py x4demoGpuC 16 35 16 2 55
x4_guarded_python x4demoTD x4ternary.py finish x4demoGpuC x4demoTernC
x4_guarded_python x4demoTE x4geodesic.py x4demoPulseC1 x4demoGeoA .60 6 7 .000004
x4_guarded_python x4demoTF x4ternary.py prepare x4demoPulseC1 x4demoGeoPr .00000040 .00000020 .60 .000001 1480 x4demoGeoA+.83+.00001 .00005
x4_guarded_gpu x4demoTG x4terngpu.py x4demoGeoPr 0 16 16 1 50
x4_guarded_gpu x4demoTH x4terngpu.py x4demoGeoPr 16 35 16 1 50
x4_guarded_python x4demoTI x4ternary.py finish x4demoGeoPr x4demoDbCurve 0 35 22 4 540
```

在 x4pulse0 上直接作相同的二阶测试时，[混合偏导一致性断言](runs/x4geoBderive.log)未通过，因而没有把该矩阵当作可用的 Hessian。[x4gridprice.py](x4gridprice.py)进一步检查名义处方在 30°、656.2725 nm、切向上的整数滞后。该项在 256 网格的实数滞后为 17.00000001249，几何扰动后会跨越相邻插值区间。[左右梯度检验](runs/x4pulseLag_lag.json)中，分别从两侧外推到同一点，梯度跳变范数约为 1.78 × 10⁻⁶。按非负约束乘子加两侧梯度凸组合拟合，最小一阶残差约为 2.89 × 10⁻⁵。512 网格中对应滞后为 34.06666669，左右外推的梯度只相差约 7.50 × 10⁻¹¹。这个差异解释了为何在此处简单跨插值区间的中心差分不可靠，不能据此称已经达到局部最优。两网格均保留指定的线性插值规则。

```bash
x4_guarded_python x4demoTJ x4gridprice.py x4demoPulse0 x4demoPulseLag .65
```

### 五片同步换材的块搜索

[x4five.py](x4five.py)从部分玻璃固定的色散松弛解出发。由正乘子活动集构造含二次罚函数的拉格朗日模型，考查不同的法向罚系数和几何阻尼，另以硬性保持原接触的等式模型作对照。代入几何极小点后的材料代价由 5 项单片代价、10 项成对代价和常数构成。针对每片玻璃，取既靠近松弛点或实际原点、又在其他四片色散允许补偿时具有较小条件代价的候选。

[x4fivegpu.py](x4fivegpu.py)在 GPU 上对前三片的每个固定取值精确搜索后两片的最低二次模型代价。前三片与后两片的划分只影响保留的候选多样性。用 [14⁵ 个组合的小规模试验](runs/x4fiveTest_five.json)做 CPU 直接枚举，两个罚函数设定下所有 [14³ 个条件最小值](runs/x4fvVerify.log)与 GPU FP64 的差值均不超过 2.17 × 10⁻¹⁸。统计组合数时不同的罚系数可能对同一个组合反复计算，未将其合计为不同设计总数。

对 [x4elasticN](runs/x4elasticN_relax.json) 的五片松弛结果，固定第 3、4、5 片，给第 2、6、7、1、8 片各取 105 种候选，形成 [12,762,815,625 组](runs/x4fiveN_five.json)。每个模型保留 3,000 个不同前缀，再取每个模型最好的 330 个，经去重后对 [1,117 个候选](runs/x4fiveNA_menu.json)重新解非负乘子约束规划。一个容易误读的极小值是硬性保持活动接触模型给出的 0.00282214829。[重新求和和显式代入几何](runs/x4fiveN_five_audit.json)均复现该局部数值，但其要求一次走出约 11.84 个几何尺度，远超线性化可用范围。因此这个值不能作为成像成绩。

```bash
x4_guarded_python x4demoUA x4relax.py x4demoPulseC1,x4demoElasticM,345,.60,fast
x4_guarded_python x4demoUB x4relax.py x4demoPulse0,x4demoElasticN,345,.65,wide
x4_guarded_python x4demoUC x4relax.py x4demoPulseC1,x4demoElasticP,234,.60,wide
x4_guarded_python x4demoUD x4five.py prepare x4demoElasticM x4demoFiveTest 12768 .60 14 test
x4_guarded_gpu x4demoUE x4fivegpu.py x4demoFiveTest 0 2 3000 12500
x4_guarded_python x4demoUF x4five.py verify x4demoFiveTest
x4_guarded_python x4demoUG x4five.py prepare x4demoElasticN x4demoFiveN 26718 .65 105 full
x4_guarded_gpu x4demoUH x4fivegpu.py x4demoFiveN 0 6 3000 12500
x4_guarded_python x4demoUI x4five.py finish x4demoFiveN x4demoFiveNA 330 28 4
x4_guarded_python x4demoUJ x4five.py diagnostic x4demoFiveN
x4_guarded_python x4demoUK x4five.py prepare x4demoElasticM x4demoFiveM 21678 .60 108 full
x4_guarded_gpu x4demoUL x4fivegpu.py x4demoFiveM 0 4 3200 13000
x4_guarded_python x4demoUM x4five.py finish x4demoFiveM x4demoFiveMB 460 32 4
x4_guarded_python x4demoUN x4five.py prepare x4demoElasticP x4demoFiveP 56718 .60 104 full
x4_guarded_gpu x4demoUO x4fivegpu.py x4demoFiveP 0 6 3900 13000
x4_guarded_python x4demoUP x4five.py finish x4demoFiveP x4demoFivePA 440 28 4
```

### 灰绿组合的两个网格实测和光子代价

第 3 片保持 Rubin-grey，在第 8 片上对比 Rubin-clear 与 Rubin-green。三条实折射率相同，三条吸收系数不同。光线随瞳坐标改变玻璃内程长，幅度权重为 $A=\exp(-\alpha\ell/2)$。同一波长瞳面内均匀衰减将在归一化 OTF 中约去，非均匀衰减会改变相邻瞳点乘积的相对权重。这给出可独立检验的物理解释。

在固定几何的[替换试验](runs/x4mintC_release.json)中，256 网格损失从 0.00295014944 降到 0.00294056541。放开焦距、光圈和全部几何的[乘子求解](runs/x4mintSoft_wave.json)又降到 0.00294045800。[改用 512 网格求解](runs/x4mintFine_twins.json)对复核分数仅改善约 4.1 × 10⁻¹⁰，256 网格损失反增约 6.0 × 10⁻¹⁰。导出前一版，保留两种网格的独立记录。

- [x4fern 处方](models/x4fern.optiland.json)由[原版 v2.1.0](models/x4fern.report.json)给出正式合格分数 **0.002940457997476186**，以其 512 网格八个 MTF 分量重算为 **0.002949884923989859**。独立线性自相关给出 [256 网格 0.002940457997557](runs/x4fern_256.json) 和 [512 网格 0.002949884924072](runs/x4fern_512.json)。512 网格距 0.00295 的余量仅约 1.15 × 10⁻⁷。512 是交叉复核，排名仍以 256 原分为准。
- 真实球面光阑位于第 3、4 片共享界面。焦距 23.52001 mm，F 数 3.800002。[球冠比](runs/x4fern_audit.json)为 0.999696，最小机械间隔约 18.97 µm，最小折射余弦约 0.501。[121 个视场的最大 RMS](runs/x4fern_ray_audit.json)约 1.263 µm。四个比赛视场采用 [16、32、64 环](runs/x4mintSoft_rms_grid.json)时相邻结果相对差小于 2.6 × 10⁻¹²。[畸变峰值](runs/x4mintSoft_distortion.json)在约 29.67024°，达 1.99983079%。
- 三条波长跨视场的[最低瞳平均体透射率](runs/x4fern_iso_256.json)分别为 60.18%、54.64%、46.10%。[未镀膜单程近似](runs/x4fern_fresnel.json)的最低值只有 15.18%。这套处方以更多光量换取归一化 MTF，单独归入灰绿组合。其[最小非光阑通光余量](runs/x4fern_fixed_rim.json)约 0.150 µm。在固定孔径、无补偿的 [512 个扰动样本](runs/x4fern_holdout.json)中，全部诊断同时通过的数量为 0。名义判分合格不能保证实物可制造性。

另用 [x4snr.py](x4snr.py) 检验弱正弦图案的光子代价。假设三线入射光子数相等，探测器响应相等，仅计体吸收，已知相位并在一个周期均匀采样。将各波长的复 OTF 以 d 线主光线配准，得到 $M_{\mathrm{eff}}=|\sum T_w O_w|/\sum T_w$。在微弱对比度极限下，泊松计数对对比度的 Fisher 信息为每入射光子 $\bar T M_{\mathrm{eff}}^2/2$，再跨四场和两个方向求平均。结果见[完整数表](runs/x4spectraPanel_snr.csv)与[复核原始量](runs/x4spectraPanel_snr.json)。

| 设计 | 三色四场平均体透射率 | 20 lp/mm 每入射光子信息 | 达到 x4pulse 同等信息所需相对入射量 |
|---|---:|---:|---:|
| x4pulse | 66.79% | 0.29888 | 1.0000 |
| x4pulseC2 | 65.02% | 0.29106 | 1.0269 |
| x4fern | 58.13% | 0.26058 | 1.1470 |
| x4haven2 | 67.25% | 0.30030 | 0.9953 |

这里的相对入射量只对应上述统计模型。真实反射、镀膜、多次反射、传感器噪声、光谱响应及各场物面亮度均可能改变排序。

```bash
x4_guarded_python x4demoVA x4clear.py x4demoPulseC2 x4demoMintC green
x4_guarded_python x4demoVB x4focal.py x4demoMintC,x4demoMintSoft,.43,small,split
x4_guarded_python x4demoVC x4twins.py metrics x4demoMintSoft x4demoMintSoft
x4_guarded_python x4demoVD x4twins.py refine x4demoMintSoft x4demoMintFine .46 precise
x4_guarded_python x4demoVE x4glue.py x4demoMintSoft x4demoFern
x4_guarded_python x4demoVF x4faceaudit.py x4demoFern
x4_guarded_python x4demoVG x4iso.py x4demoFern 256
x4_guarded_python x4demoVH x4glue.py flux x4demoFern
x4_guarded_python x4demoVI x4glassq.py x4demoFern
x4_guarded_python x4demoVJ x4field.py x4demoFern,61
x4_guarded_python x4demoVK x4loss.py x4demoFern
x4_guarded_python x4demoVL x4qedge.py x4demoFern
x4_guarded_python x4demoVM x4sensitivity.py validation x4demoFern
x4_guarded_python x4demoVN x4snr.py x4demoPanel x4demoPulse x4demoPulseC2 x4demoFern x4demoHaven2
```

### 第 5 片材料对蓝光的选择性吸收

[x4rad.py](x4rad.py) 检查了 SCHOTT:SF6G05。首先将实折射率和几何固定，单独替换吸收向量，在 96 网格上[逐片计算](runs/x4radA_rad.json)。第 5 片使损失下降 39.35 × 10⁻⁶，与吸收方向导数预报的 40.24 × 10⁻⁶ 接近，三线最低体透射率降至 55.65%。随后按此材料真实折射率重建光路，[256 网格实材估计](runs/x4radZ_rank256.csv)恶化至 0.00354802。区分两个步骤可以防止把独立指定折射率和吸收而得到的反事实下降误作参赛收益。

锁定第 3、5 片，在其余六片色散凸包和全部几何上优化，[松弛模型](runs/x4radElasticC_relax.json)到 0.00290481。进一步[联合落定第 4、7 片](runs/x4radPairC_pair.json)，三种候选的阶段值分别为 [0.00299809](runs/x4radStep0_step.json)、[0.00297092](runs/x4radStep1_step.json)、[0.00297306](runs/x4radStep3_step.json)。此时仍有四片未落定，未把它们导出为处方。这一对照明确了当前瓶颈，材料的吸收收益必须与可实现色散、剩余几何自由度一起分析。

```bash
x4_guarded_python x4demoWA x4rad.py map_power x4demoPulse0 x4demoRadA 96
x4_guarded_python x4demoWB x4rad.py menu x4demoPulse0 x4demoRadMenu 512678
x4_guarded_python x4demoWC x4bridge.py x4demoRadMenu,x4demoRadZ,0+1,.48,.105,104
x4_guarded_python x4demoWD x4actual.py x4demoRadZ,2
x4_guarded_python x4demoWE x4relax.py x4demoRadZ0,x4demoRadElastic,35,.52,fast x4demoRadZ0,x4demoRadElasticB,345,.535,fast x4demoRadZ0,x4demoRadElasticC,35,.54,wide
x4_guarded_python x4demoWF x4five.py prepare x4demoRadElasticB x4demoFiveRad 26718 .535 116 full
x4_guarded_gpu x4demoWG x4fivegpu.py x4demoFiveRad 0 6 4800 11000
x4_guarded_python x4demoWH x4spectral.py menu x4demoRadElasticC x4demoRadOptC .525 32 23085
x4_guarded_python x4demoWI x4pairfree.py select x4demoRadElasticC 47 x4demoRadPairC .525 .00000062 1100 24
x4_guarded_python x4demoWJ x4pairfree.py stage x4demoRadPairC x4demoRadStep 0+1+3 light .525
```

### 从随机样本到有界扰动的证明

沿用同一 31 维盒，15 个曲率的相对半宽为 10⁻⁴，15 个轴向步长各 ±2 µm，光阑半径 ±0.5 µm。固定玻璃、其余孔径和像面补偿策略。对中心厚度、边缘厚度、间隔、球冠、后焦距、总长、近轴焦距、F 数、通光和畸变分别作诊断。

[x4box.py](x4box.py) 将各维归一为 $\|u\|_\infty\leq 1$，一阶最坏余量为 $g_i(0)-\|\nabla g_i(0)\|_1$，中心差分步长取归一化半宽的 1%。每类选预测最危险的三行，取 $u=-\operatorname{sign}\nabla g_i(0)$ 对全部光路重追迹，去除重复方向。31 个视场、三色、中心及两圈共 97 个光瞳点检查通光，在 0.25° 步长上另查畸变。该方向样本有意偏向极端组合，不据此估计良率。

| 实材处方 | 不利方向总数 | 至少一项未通过的方向 | 机械几何全盒证明 | 近轴 EFL、F 数全盒证明 |
|---|---:|---:|---|---|
| [x4pulse](runs/x4pulse_box.json) | 24 | 24 | [未通过](runs/x4pulse_proof.json) | 未通过 |
| [x4fern](runs/x4fern_box.json) | 25 | 25 | [未通过](runs/x4fern_proof.json) | 未通过 |
| [x4haven2](runs/x4haven2_box.json) | 25 | 7 | [总长越限](runs/x4haven2_proof.json) | 通过 |

x4haven2 在 512 个配对留出样本上全部通过，仍有确定的反例。15 个轴向步长同时取正端点会使总长增加 30 µm，超过原余量 21.6 µm。全非线性重算后，最不利光瞳方向的余量约 −0.237 µm，畸变最坏方向超过上限 0.0924 个百分点。这解释了为什么需要分开预算各类几何余量。

[x4proof.py](x4proof.py) 进一步只对可解析包围的量给出全盒证明。将冻结报告的十进制输入解释为精确有理数。物理机械半径取每片两端的最大半径，胶合组共享。先验证球冠及受扰光阑仍在外侧镜坯内。球面弧矢 $s(c,r)$ 对有符号曲率单调增加。任意两面差值关于半径的导数符号固定，因为 $c/\sqrt{1-c^2r^2}$ 随曲率增加。故两面净空的最小值只需检查轴线和共同半径端点，前面取曲率上界、后面取下界，全部轴向步长取下界。用整数平方根包围根号，分母尺度为 $10^{35}$。这给出所有 105 对表面净空及各中心、边缘厚度的可靠下界。总长和后焦距直接求区间端点。

对 d 线平行入射的近轴高度与约化角执行 $C\gets C-(n'-n)cA$ 和 $A\gets A+dC/n'$。记录光阑高度 $a$。各变量保留仿射形式 $x=x_0+b_x^\top u+e_x,\ |e_x|\le r_x$。乘法保留常数项与一次项，余项半宽取

$$
|x_0|r_y+|y_0|r_x+(\|b_x\|_1+r_x)(\|b_y\|_1+r_y).
$$

此式包含所有高阶乘积。逐步验证 $C<0$ 后，利用 $E=-1/C,\ F=-a/(2RC)$，只需证明 $1+23.52C>0,\ 1+24.48C<0,\ a+7.6RC>0,\ a+8.4RC<0$。所有正负判定均用有理数，输出表仅在展示时取浮点数。包围下界小于零一般仅说明证明不充分。该证明范围不含偏斜光线、透射、全场畸变或实际成像质量。

```bash
x4_guarded_python x4demoXA x4box.py certified x4demoPulse x4demoFern x4demoHaven2
x4_guarded_python x4demoXB x4proof.py x4demoPulse x4demoFern x4demoHaven2
```

### 单灰加透明第 8 片的正式复核

[x4sunbeam](models/x4sunbeam.optiland.json) 是前述 x4pulseC2 的 15 面导出文件。初次评分和第一次重试遇到外部内存压力，原监控程序分别终止了两个进程，详见[初次记录](runs/x4sunbeamJudge.log)和[中止的重试](runs/x4sunbeamRetry.log)。在可用内存稳定恢复至 9 GiB 以上后，由 [x4resume.py](x4resume.py) 读取同一已冻结 JSON 交给原版评分器，核对运行前后字节不变。[重试日志](runs/x4sunbeamRetryB.log)和[独立文件核验](runs/x4sunbeam_audit.json)中的 SHA-256 一致。

- [正式合格分数](models/x4sunbeam.report.json)为 **0.0029501494433475522**，距 0.00295 尚差 1.49 × 10⁻⁷。[独立 512 网格](runs/x4sunbeam_512.json)为 0.00295961217944，尚差 9.61 × 10⁻⁶。两网格的逐项 MTF 差均小于 1.02 × 10⁻¹¹。
- [三色最低瞳平均体透射率](runs/x4sunbeam_iso_256.json)为 65.27%、63.82%、61.59%。[无镀膜近似](runs/x4sunbeam_fresnel.json)的最低值为 20.27%。[121 场最大 RMS](runs/x4sunbeam_ray_audit.json)约 1.257 µm，[四场 16、32、64 环相邻 RMS 相对差](runs/x4pulseC2_rms_grid.json)不超过 3.1 × 10⁻¹²。[最小通光余量](runs/x4sunbeam_fixed_rim.json)为约 0.1505 µm。
- 分数优于 65% 以上的 x4pulse，原因含光量与材料变化。若设计要求最低体透射率不低于 65%，这两份中只有 x4pulse 符合。

```bash
x4_guarded_python x4demoXC x4glue.py x4demoPulseC2 x4demoSunbeam
x4_guarded_python x4demoXD x4faceaudit.py x4demoSunbeam
x4_guarded_python x4demoXE x4iso.py x4demoSunbeam 256
x4_guarded_python x4demoXF x4glue.py flux x4demoSunbeam
x4_guarded_python x4demoXG x4glassq.py x4demoSunbeam
x4_guarded_python x4demoXH x4field.py x4demoSunbeam,61
x4_guarded_python x4demoXI x4sensitivity.py validation x4demoSunbeam
x4_guarded_python x4demoXJ x4box.py certified x4demoSunbeam
x4_guarded_python x4demoXK x4proof.py x4demoSunbeam
```

### 固定第 3、5、7 片后的 GPU 五片搜索

为了判断高透射路线能否追上灰绿组合，保留两套真实处方的灰玻璃、第五片和第七片，在其余五片与几何之间重复拉格朗日松弛和离散投影。60% 阈值从 x4pulseC1 出发，65% 阈值从 x4pulse0 出发。[Q 松弛点](runs/x4elasticQ_relax.json)与 [R 松弛点](runs/x4elasticR_relax.json)的模型值分别为 0.00290018 和 0.00290106。

每个位置选 123 或 124 项，GPU 每个二次模型分别扫描 $123^5=28\,153\,056\,843$ 或 $124^5=29\,316\,250\,624$ 个离散项。两种设置各六个模型，组合存在交集。两批均用 RTX PRO 4500 Blackwell、FP64、禁用 TF32、共享 GPU 锁和 15% 目标占空比，见 [Q 运行记录](runs/x4fiveQ01.log)、[R 运行记录](runs/x4fiveR01.log)。两批监控合计的 GPU 温度、采样功率与采样占用峰值分别为 45°C、61.94 W、46%。系统采样量可包含其他进程，瞬时负荷和求解器目标占空比是不同量。

每个模型取 5,000 项，在 CPU 独立重算完整二次型，[Q](runs/x4fiveQ_five_audit.json) 和 [R](runs/x4fiveR_five_audit.json) 的最大差均不超过 1.31 × 10⁻¹⁸。再选部分候选重解几何不等式和主动集，见 [Q 分组](runs/x4fiveQA_menu.json)、[R 分组](runs/x4fiveRA_menu.json)。真实材料曲线跟踪后，[Q 的 256 网格最小损失](runs/x4liftQ_rank256.csv)为 0.00295776，[R](runs/x4liftR_rank256.csv)为 0.00295708，均未改进各自实材起点。GPU 排序校验只验证有限二次模型，不能充当完整光学评分。

```bash
x4_guarded_python x4demoLA x4relax.py x4demoPulseC1,x4demoElasticQ,357,.60,wide
x4_guarded_python x4demoLB x4five.py prepare x4demoElasticQ x4demoFiveQ 42618 .60 123 full
x4_guarded_python x4demoLC x4relax.py x4demoPulse0,x4demoElasticR,357,.65,wide
x4_guarded_python x4demoLD x4five.py prepare x4demoElasticR x4demoFiveR 42681 .65 124 full
x4_guarded_gpu x4demoLE x4fivegpu.py x4demoFiveQ 0 6 5000 13000
x4_guarded_gpu x4demoLF x4fivegpu.py x4demoFiveR 0 6 5000 13000
x4_guarded_python x4demoLG x4five.py finish x4demoFiveQ x4demoFiveQA 450 32 4
x4_guarded_python x4demoLH x4five.py finish x4demoFiveR x4demoFiveRA 450 32 4
x4_guarded_python x4demoLI x4five.py diagnostic x4demoFiveQ
x4_guarded_python x4demoLJ x4five.py diagnostic x4demoFiveR
x4_guarded_python x4demoLK x4bridge.py x4demoFiveQA,x4demoLiftQ,0+1,.60,.17,76 x4demoFiveRA,x4demoLiftR,0+3,.65,.17,76
x4_guarded_python x4demoLL x4actual.py x4demoLiftQ,2 x4demoLiftR,4
```

### 用各类乘子独立分配制造余量

[x4hardmargin.py](x4hardmargin.py) 从 x4pulse0 出发调整工程边界。镜坯半径放大前，先将球冠指标距 1 的差每步扩大约 2.15 倍。这样避开球冠接近赤道时弧矢导数急剧变化造成的不可行跨步。每步保留两个球冠接触方向和真实最大半径，使用原物理光阑。总长单独留 32 µm，中心厚度、边缘厚度和后焦距各留 3.48 µm。几何公差检查与正式评测相互独立。

[初始方案 x4canopyA](runs/x4canopyA_wave.json) 估计为 0.00303179323，最低瞳平均体透射率为 66.32%。其[非线性不利方向](runs/x4canopyA_box.json)通过 24/24，[配对预览](runs/x4canopyA_preview.json)通过 128/128，仍只是开发候选。[物理表面](runs/x4canopyAtest_face.json)最小空气间隔为 32.4 µm，而不利方向下轴向间隔仅损失 2 µm。此处最昂贵的机械约束是第 4、5 片之间的空气间隔。该行乘子约为 9.25 × 10⁻⁴ 每毫米，球冠上限的乘子为 1.33 × 10⁻³，活动畸变行约 1.37 × 10⁻²，F 数下限约 1.31 × 10⁻³。局部一阶估计表明，把空气间隔从 32.4 µm 改为 8.5 µm，且不降低镜坯通光余量，可单独降低约 2.21 × 10⁻⁵。实际处方还需重解并检验活动约束的变化。

```bash
x4_guarded_python x4demoHA1 x4hardmargin.py x4demoPulse0,x4demoCanopyA,108,58,.0174,.983,.65,23.585,3.8116,32,short
x4_guarded_python x4demoHA2 x4glue.py test x4demoCanopyA
x4_guarded_python x4demoHA3 x4box.py development x4demoCanopyA
x4_guarded_python x4demoHA4 x4sensitivity.py preview x4demoCanopyA
```

接着把径向通光裕量与轴向空气间隔下限拆开，沿 A→B→D 进行局部求解。三个方案都使用 x4pulse0 的真实 8 片材料。应用乘子判断时要注意，约束会在新位置脱离活动集。B、D 最终实测空气间隔均高于设定下限，对应行的乘子已为零。下表均为独立重算值，正式导出结果另列。

| 模型 | 256 网格损失 | 空气间隔下限 | 实际最小间隔 | 最低体透射率 | 球冠指标 | 非线性不利方向通过数 |
|---|---:|---:|---:|---:|---:|---:|
| [A](runs/x4canopyA_wave.json) | 0.00303179323 | 32.4 µm | [32.40 µm](runs/x4canopyAtest_face.json) | 66.32% | 0.982545 | [24/24](runs/x4canopyA_box.json) |
| [B](runs/x4canopyB_wave.json) | 0.00299813945 | 8.5 µm | [25.57 µm](runs/x4canopyBtest_face.json) | 66.18% | 0.998068 | [24/24](runs/x4canopyB_box.json) |
| [D](runs/x4canopyD_wave.json) | 0.00299379330 | 4.5 µm | [25.50 µm](runs/x4canopyDtest_face.json) | 66.17% | 0.999356 | [24/24](runs/x4canopyD_box.json) |

D 在开发用 [128 个配对样本](runs/x4canopyD_preview.json)上通过全部几何诊断。最不利方向非线性重算时，最小非光阑通光余量约 1.29 µm，畸变距上限仅约 0.00786 个百分点。其[名义畸变峰值](runs/x4canopyD_distortion.json)为 1.79004%，位置在约 28.302°。[几何 RMS 的 16、32、64 环相邻网格](runs/x4canopyD_rms_grid.json)最大相对差约 3.52 × 10⁻¹²。峰值位置与 x4pulse 有别，故重新检查了中间角度。

```bash
x4_guarded_python x4demoHB1 x4hardmargin.py x4demoCanopyA,x4demoCanopyB,78,47,.01780,.9984,.65,23.58,3.80945,31.5,direct,8.5
x4_guarded_python x4demoHB2 x4glue.py test x4demoCanopyB
x4_guarded_python x4demoHB3 x4box.py development x4demoCanopyB
x4_guarded_python x4demoHB4 x4sensitivity.py preview x4demoCanopyB
x4_guarded_python x4demoHD1 x4hardmargin.py x4demoCanopyB,x4demoCanopyD,69,43,.01790,.99965,.65,23.58,3.80885,31.2,tight,4.5
x4_guarded_python x4demoHD2 x4glue.py test x4demoCanopyD
x4_guarded_python x4demoHD3 x4box.py development x4demoCanopyD
x4_guarded_python x4demoHD4 x4sensitivity.py preview x4demoCanopyD
```

### 在 GPU 上逐点核验真实光路

[x4stresspack.py](x4stresspack.py) 从冻结的原评分报告恢复 15 个物理面，核对每份 JSON 的 SHA-256，并读取真实三线折射率、吸收系数、间距和通光半径。[x4stressgpu.cu](x4stressgpu.cu) 用 FP64 逐点求解球面光阑瞄准、Snell 折射、光程与体吸收。对于某表面，把前一顶点延伸到交点的有符号距离记为 L，出射延伸到下一顶点的距离记为 D。相位的光程增量为 $n_{\rm in}L+n_{\rm out}D$，功率吸收指数增量为 $\alpha_{\rm in}L+\alpha_{\rm out}D$。各段相加后，顶点平面引入的延伸量抵消。逐光线检查真实交点前向、非光阑孔径内通过和瞄准收敛，任何一个有效采样光线失败便标记该处方失败。所有玻璃直接跨物理界面折射。

[x4stressgpu.py](x4stressgpu.py) 复用本地 [wide.cu](wide.cu) 的光线切向量传播和 [screen.cu](screen.cu) 的波前与复数自相关，再以 d 线主光线做三色配准。每个 GPU 小批次通过 CUDA 事件计时，累加空闲时段，目标 15% 占空比。各次运行仍受原温控和共享锁保护。

| 名义处方 | [256 GPU](runs/x4cudaCheckA.log) | [512 GPU](runs/x4cudaCheckB.log) |
|---|---:|---:|
| x4pulse | 0.002951132048440 | 0.002960607894963 |
| x4sunbeam | 0.002950149443436 | 0.002959612179446 |
| x4fern | 0.002940457997560 | 0.002949884924074 |
| x4haven2 | 0.003075508986714 | 0.003085295612564 |

这四份处方的逐项 MTF 与[独立 CPU 追迹](rays.cpp)的最大绝对差小于 1.80 × 10⁻¹³。此处两种数值实现核对同一光学量，原版 v2.1.0 继续独立承担正式判分。

```bash
x4_guarded_python x4demoGC1 x4stresspack.py x4demoGpuRef 0 x4demoPulse x4demoSunbeam x4demoFern x4demoHaven2
x4_guarded_gpu x4demoGC2 x4stressgpu.py x4demoGpuRef x4demoCudaNominal 256 0 4 1
x4_guarded_gpu x4demoGC3 x4stressgpu.py x4demoGpuRef x4demoCudaDense 512 0 4 1
x4_guarded_python x4demoGC4 x4stresscompare.py x4demoDirect none x4demoCudaNominal x4demoCudaDense
```

### 正式稳健处方 x4canopy

[真实处方](models/x4canopy.optiland.json)是开发端点 D 的物理导出，[冻结 v2.1.0 报告](models/x4canopy.report.json)为 **0.002993793303435739**，比 x4haven2 的 0.0030755089867998435 低约 2.66%。[独立复算](runs/x4canopy_audit.json)的 256、512 网格分别为 0.002993793303515、[0.003003392063187](runs/x4canopy_512.json)，逐项 MTF 最大绝对差小于 7.90 × 10⁻¹²。焦距 23.76253 mm，F 数 3.80885。最低瞳平均体透射率[为 66.17%](runs/x4canopy_iso_256.json)，未镀膜单程估计[为 21.24%](runs/x4canopy_fresnel.json)。[61 场完整 256 网格平均损失](runs/x4canopy_angles_61.json)为 0.00289891，最差 20 lp/mm MTF 为 0.93069。[121 场最大几何 RMS](runs/x4canopy_ray_audit.json)为 1.370 µm，[非光阑最小通光余量](runs/x4canopy_fixed_rim.json)为 10.42 µm。

在 31 维扰动盒内，[有理数包围](runs/x4canopy_proof.json)证明以下各项同时成立。EFL 介于 23.71692 与 23.80831 mm，F 数严格介于 3.8 与 4.2，所有面间距大于 23.497 µm，最小中心厚度和后焦距距下限均超过 0.579 µm，边厚距下限超过 1.031 µm，总长距上限超过 1.199 µm。上述结论只针对固定折射率、固定同轴结构和设定的误差盒。真实装调还涉及偏心、倾斜、曲面面形、材料和温度等因素。

[不利方向复核](runs/x4canopy_box.json)通过 24/24，[预设的留出诊断](runs/x4canopy_holdout.json)通过 512/512，再换独立扰乱种子 73531，Sobol 前 1,024 个点连同中心反射得到 2,048 个新样本。以下结果来自同一组误差向量和固定焦面。四场几何 RMS 取各样本内四场最差值后再统计。判断“通过”时检查几何、孔径和畸变，不对受扰后的 RMS 或 MTF 设置额外门槛。

| 处方 | 通过数 | 最小通光余量 | 畸变最大值 | 最差场 RMS 中位数 | 最差场 RMS 的 90% 分位 | 全部最大 RMS |
|---|---:|---:|---:|---:|---:|---:|
| [x4canopy](runs/x4canopy_replicate.json) | 2048/2048 | 6.72 µm | 1.895% | 1.805 µm | 3.066 µm | 5.128 µm |
| [x4haven2](runs/x4haven2_replicate.json) | 2048/2048 | 6.05 µm | 1.966% | 1.942 µm | 3.587 µm | 5.803 µm |

全盒近轴与机械证明只对 x4canopy 成立。x4haven2 的确定总长反例说明，即便两个有限样本组都无越限，也不足以推断全盒或实际加工良率。

```bash
x4_guarded_python x4demoHV1 x4glue.py x4demoCanopyD x4demoCanopy
x4_guarded_python x4demoHV2 x4faceaudit.py x4demoCanopy
x4_guarded_python x4demoHV3 x4iso.py x4demoCanopy 256
x4_guarded_python x4demoHV4 x4glue.py flux x4demoCanopy
x4_guarded_python x4demoHV5 x4glassq.py x4demoCanopy
x4_guarded_python x4demoHV6 x4field.py x4demoCanopy,61
x4_guarded_python x4demoHV7 x4proof.py x4demoCanopy
x4_guarded_python x4demoHV8 x4box.py certified x4demoCanopy
x4_guarded_python x4demoHV9 x4sensitivity.py validation x4demoCanopy
x4_guarded_python x4demoHV10 x4sensitivity.py external x4demoCanopy x4demoHaven2
```

### 直接在真实处方的材料坐标上做 GPU 排序

[x4activefive.py](x4activefive.py) 在真实材料端点 x4pulseC2 和 x4pulse0 上，固定第 3、4、7 片并同时调整第 1、2、5、6、8 片。两种模型的每个位置保留 132 种材料，每个代理模型扫描 $132^5=40\,074\,642\,432$ 种组合。60% 透射要求用了四种二次模型，65% 要求用了六种。第一批因外部温度升高在[原监控器](runs/x4fiveS01.log)处停止，恢复后在共用锁下完成 [S](runs/x4fiveS02.log) 和 [T](runs/x4fiveT01.log)。[S 数值复核](runs/x4fiveS_five_audit.json)和 [T 数值复核](runs/x4fiveT_five_audit.json)均显示，CPU 完整二次型与 GPU 保留项的最大差小于 1.31 × 10⁻¹⁸。

先单独替换第 5 片，并允许几何补偿。SCHOTT:N-SF66 与原 SF66 的 d 线折射率非常接近，但另外两条线的差不能忽略。采用 N-SF66、P-SF67、SUMITA:K-PSFn1 的[实材 256 网格损失](runs/x4forcedA_rank256.csv)分别为 0.00302040、0.00301359、0.00297221，均未改进起点。

[S 排序](runs/x4fiveSA_menu.json)的首选组合在受约束二次规划中估计为 0.00294963。第 5、6、8 片分别为 SUMITA:K-PSFn2、HOYA:TAF5、NSG:Pilkington-Optiwhite，这组材料与此前三片搜索的 x4ternB0 相同。[沿非线性材料路径重新实现](runs/x4liftS_rank256.csv)为 0.00297209，[继续精修](runs/x4opticS_wave.json)至 0.00296988。对比 [T 排序](runs/x4fiveTA_menu.json)，最佳项仍接近原材料，另两种非平凡变化的[实材估计](runs/x4liftT_rank256.csv)为 0.00295739 和 0.00296000。两种方法的负结果都保留，以区别代理排序与最终成像性能。

```bash
x4_guarded_python x4demoAS1 x4activefive.py anchor x4demoPulseC2 x4demoFiveS 52618 .60 132 tight
x4_guarded_python x4demoAT1 x4activefive.py anchor x4demoPulse0 x4demoFiveT 52681 .65 132 full
x4_guarded_python x4demoAS2 x4activefive.py direct x4demoPulseC2 x4demoForced5
x4_guarded_python x4demoAS3 x4bridge.py x4demoForced5,x4demoForcedA,0+1+2,.60,.245,75
x4_guarded_python x4demoAS4 x4actual.py x4demoForcedA,3
x4_guarded_gpu x4demoAS5 x4fivegpu.py x4demoFiveS 0 4 6100 12500
x4_guarded_gpu x4demoAT5 x4fivegpu.py x4demoFiveT 0 6 6100 12500
x4_guarded_python x4demoAS6 x4five.py finish x4demoFiveS x4demoFiveSA 780 40 6
x4_guarded_python x4demoAT6 x4five.py finish x4demoFiveT x4demoFiveTA 700 40 6
x4_guarded_python x4demoAS7 x4five.py diagnostic x4demoFiveS
x4_guarded_python x4demoAT7 x4five.py diagnostic x4demoFiveT
x4_guarded_python x4demoAS8 x4bridge.py x4demoFiveSA,x4demoLiftS,0+5+8+10,.60,.17,76 x4demoFiveTA,x4demoLiftT,1+3,.65,.17,76
x4_guarded_python x4demoAS9 x4actual.py x4demoLiftS,11 x4demoLiftT,4
x4_guarded_python x4demoAS10 x4focal.py x4demoLiftS0,x4demoOpticS,.60,small,split
```

### 固定像面上的成像质量对照与未完成批次

[x4fieldstress.py](x4fieldstress.py) 以相同的 31 维误差向量对比 x4canopy 与 x4haven2。取种子 73531 的前八个 Sobol 点及其中心反射，另取两套处方各自的几何 RMS 最大样本，后两者不计入 16 样本平均值。逐点重追 256 网格完整波前与彩色 MTF。16 个成对样本均通过孔径、几何、畸变等检查。以下为[完整双设计、四频率结果](runs/x4pairReal_fieldstress.json)，数值是对应空间频率下四场两方向的平均平方损失，越小越好。固定原始像面、无重新对焦，结果仅说明这组压力样本的表现。

| 频率 lp/mm | x4haven2 平均损失 | x4canopy 平均损失 | 相对降低 | x4canopy 较优的样本 |
|---:|---:|---:|---:|---:|
| 20 | 0.00341289 | 0.00330631 | 3.12% | 12/16 |
| 40 | 0.01526465 | 0.01487432 | 2.56% | 12/16 |
| 80 | 0.06686986 | 0.06573597 | 1.70% | 12/16 |
| 100 | 0.10535123 | 0.10387749 | 1.40% | 12/16 |

16 个样本的平均改善不代表每个扰动方向均改善。两种额外不利样本的行号为 1682、1815。在第 1682 行，x4canopy 的 20 lp/mm 损失为 0.01217090，x4haven2 为 0.01744060。在第 1815 行，分别为 0.01205631 与 0.01376896。几何条件通过依然可能伴随明显成像退化。

GPU 侧另将 2,048 个扰动加一个名义样本逐套打包到 [x4gpuPanel](models/x4gpuPanel.npz)。[A](runs/x4gpARun.log)、[B](runs/x4gpBRun.log)、[C](runs/x4gpCRun.log)、[D](runs/x4gpDRun.log) 分别完成 384、384、411、280 行，合计 1,459 行含两个名义样本。x4canopy 名义 256 网格的 GPU 结果为 0.0029937933035149504，对独立 CPU 的逐项 MTF 最大差为 3.91 × 10⁻¹⁴。其余已完成样本全部通过几何与光线检查。尚缺 2,639 行，未给出整个 2,048 样本组的 GPU 统计。前述 2,048/2,048 只适用于各自的几何和光线诊断。[续算表](x4_resume.md)给出确切断点。

```bash
x4_guarded_python x4demoGP1 x4stresspack.py x4demoGpuPanel 10 x4demoCanopy x4demoHaven2
x4_guarded_python x4demoGP2 x4fieldstress.py x4demoPairReal x4demoCanopy x4demoHaven2
x4_guarded_gpu x4demoGP3 x4stressgpu.py x4demoGpuPanel x4demoGpA 256 0 384 3
x4_guarded_gpu x4demoGP4 x4stressgpu.py x4demoGpuPanel x4demoGpB 256 2049 2433 4
x4_guarded_gpu x4demoGP5 x4stressgpu.py x4demoGpuPanel x4demoGpC 256 384 795 3
x4_guarded_gpu x4demoGP6 x4stressgpu.py x4demoGpuPanel x4demoGpD 256 2433 2713 4
```

各批次的终点使用左闭右开约定，按真实落盘行数给出。因运行时间或温控提前结束时，下次起点应取保存记录的 end。两组独立实现的名义对照已整理在 [GPU 核验表](runs/x4direct_cudacheck.csv) 和[批次摘要](runs/x4direct_cudacheck.json)中。主表的 19 份合格处方、原评分、光学指标、留出样本及已汇总的 CUDA 分数可从[机器可读表](runs/x4_spherical_confirmations.csv)读取。空白项表示该核验尚未汇总或未执行。

### 材料凸包的目录顶点与下一步条件投影

在 [x4elasticJ](runs/x4elasticJ_relax.json) 和 [x4elasticK](runs/x4elasticK_relax.json) 的松弛解上，第 1、6、7 片的三线折射率坐标分别与 SUMITA:K-LaFK58、CDGM:H-ZLAF68C、OHARA:L-BBH1 的目录顶点相距不足 5 × 10⁻¹⁰。原松弛模型仍固定起点的吸收。由此不能推出替换这些玻璃后光学表现不变。

[x4vertices.py](x4vertices.py) 尝试先按真实折射率和吸收锁定其中两个顶点，再让其余五片与几何一同调整。首个配置 U 仅完成低阶松弛阶段，随后系统盘低于监控阈值。正常结束受保护进程，未保留 U 的可复用端点。配置 V 未开始。[中止记录](runs/x4verticesU.log)中的低阶值不计入成绩。后续步骤列于[恢复清单](x4_resume.md)。

```bash
x4_guarded_python x4demoVJ1 x4relax.py x4demoPulse0,x4demoElasticJ,3,.65,wide
x4_guarded_python x4demoVK1 x4relax.py x4demoPulseC1,x4demoElasticK,3,.60,wide
```
