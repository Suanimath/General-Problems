# 结构分支复现记录

沿用 [主复现说明](REPRODUCE.md) 的 Optiland 版本、CUDA/CPU 依赖、共享队列和温度保护。以下工作在独立副本运行，避免覆盖已锁定的文件。使用前设定 `CPU_PYTHON`、`GPU_PYTHON`、`RELEASE`、`PYTHONPATH` 及可用 CPU 核心。NVIDIA 机器需有硬件温度传感器与 NVML。使用同目录 `glass.json`、`runs/bulk_power.json`、`runs/attenuation.json` 和前一代优化结果。

## 评分与复核

在本目录执行。正式评测为主办方锁定的 CPU 路径。GPU 用于候选搜索与独立复瞳验证。已验收文件只需 `./run.sh check`，不必重新生成处方。

```bash
export RMS_CORE=23 RMS_DUTY=.24
./run.sh check branch_cone2
./run.sh check branch_cone9
```

若要从上一代 edgemix2、edgemix9 重新生成两副处方，可执行下列命令。只有全平挡圈延伸限制换成了带锥形支撑证明的圆形平面孔径约束。光阑内缘、轴向顶点间隙仍保留约 20 µm，片间空隙保留 50 µm。焦距、名义光圈与原处方完全相同。

```bash
BRANCH_CONE=1 ./run.sh cpu branch_cone branch_refine.py edgemix2,cone2,4,0,0 edgemix9,cone9,4,0,0
bash branch_validate.sh branch_cone2 branch_cone9
./run.sh cpu branch_drawing branch_draw.py branch_cone2 branch_cone9
./run.sh cpu branch_slope2 branch_derivative.py edgemix2 branch_cone2 branch_cone2
./run.sh cpu branch_slope9 branch_derivative.py edgemix9 branch_cone9 branch_cone9
RMS_TIMEOUT=115 ./run.sh gpu branch_angles branch_fields.py 256 .125 branch_cone2 branch_cone9 edgemix2 edgemix9
```

`branch_validate.sh` 仅在不存在对应报告时调用原版评测。重跑搜索时先把原报告和处方保存在不同目录。 `mount.py` 检查假想的全平垫圈，在本分支上故意保留该负间隙诊断。实际建议的支撑轮廓见 `branch_cone.py` 的正间隙证明和 `*_support.svg`，软件内的光阑符号只表示孔径定义。

## 其他物理方案

```bash
./run.sh cpu branch_abc branch_forms.py edgemix2 branch_abc 3840 32146
WIDE_DSTEP=.125 ./run.sh cpu branch_c0 branch_contact.py edgemix2 branch_c0 4
WIDE_DSTEP=.125 BRANCH_GEO=1 ./run.sh cpu branch_c1 branch_contact.py edgemix2 branch_c1 4
WIDE_DSTEP=.125 ./run.sh cpu branch_tangent branch_response.py branch_c1
./run.sh cpu branch_cpair branch_candidates.py branch_c1 branch_cp 12
./run.sh cpu branch_face branch_refine.py edgemix2,f15,15,95,1 edgemix2,f16,16,95,1
export SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.003 WIDE_STOP=.02 WIDE_DIST=.01948 WIDE_FULLSTOP=1 EFL=23.52015 FNUM=3.80005 RMS_TIMEOUT=115
./run.sh gpu branch_a2 branch_gpu.py branch_abc branch_a2 0 255
export WIDE_FULLSTOP=0 WIDE_DIST=.01935
./run.sh gpu branch_a3 branch_gpu.py branch_abc branch_a3 255 766 branch_cone2
./run.sh gpu branch_cp1 branch_contact_gpu.py branch_cp branch_cp1 510
```

完整批次 branch_a2 与 branch_a3 各自含一份同预算参考。首个试运行 branch_a1 在硬件保护暂停之后结束，未采用该批次的中间结果。其余试验的代理分与正式分数需严格区分。

## 512 网格斜率、图形、分组变更与同预算对照

下列命令接续前述实验。支撑图的 PNG 转换另需系统 librsvg 和 cairo。两组分配实验把一片镜片移到光阑的另一侧，使用同一批起点对比逐步扩大视场与直接全视场两种策略。3 和 5 代表光阑前的元件数。

```bash
./run.sh cpu branch_slope512a branch_derivative.py edgemix2 branch_cone2 branch_cone2_512 512
./run.sh cpu branch_slope512b branch_derivative.py edgemix9 branch_cone9 branch_cone9_512 512
./run.sh cpu branch_render2 branch_render.py branch_cone2 branch_cone9
BRANCH_CONE=1 WIDE_DSTEP=.125 ./run.sh cpu branch_c2 branch_contact.py branch_cp1_0 branch_c2 4
./run.sh cpu branch_three branch_reallocate.py branch_cone2 branch_three 3 473921
./run.sh cpu branch_five branch_reallocate.py branch_cone2 branch_five 5 932725
export WIDE_FULLSTOP=0 WIDE_DIST=.01935 WIDE_GAP=.05 WIDE_GUARD=.003 WIDE_STOP=.02 EFL=23.52015 FNUM=3.80005 RMS_TIMEOUT=115
SLOT=3 ./run.sh gpu branch_r3 branch_continue.py branch_three branch_r3 0 508 1
SLOT=5 ./run.sh gpu branch_r5 branch_continue.py branch_five branch_r5 0 508 1
SLOT=3 ./run.sh gpu branch_cold3 branch_continue.py branch_three branch_cold3 0 508 0
SLOT=5 ./run.sh gpu branch_cold5 branch_continue.py branch_five branch_cold5 0 508 0
BRANCH_CONE=1 ./run.sh cpu branch_p3 branch_refine.py branch_r3_0,p3,3,0,0 branch_a3_0,pc,4,0,0
BRANCH_CONE=1 ./run.sh cpu branch_p5 branch_refine.py branch_r5_0,p5,5,0,0
BRANCH_CONE=1 ./run.sh cpu branch_cn3 branch_refine.py branch_cold3_0,cn3,3,0,0
```

胶合程序 branch_contact.py 的高阶复算固定采用平挡圈，BRANCH_CONE 仅在通用 branch_refine.py 中启用锥形支撑可行域。两个分配实验的 GPU 候选在相同阶段数与每阶段迭代上限下筛选，因提前剔除不可追迹个体，实际射线数及总时间可以不同。CPU 精修按收敛准则提前结束。

## 模块替换与不同光阑下的玻璃重配

```bash
BRANCH_CONE=1 ./run.sh cpu branch_cn5 branch_refine.py branch_cold5_0,cn5,5,0,0
SLOT=3 ./run.sh gpu branch_h3 branch_hull.py branch_cold3,branch_r3 branch_h3 305728 84
SLOT=3 ./run.sh gpu branch_cold3b branch_continue.py branch_three branch_cold3b 508 1152 0
./run.sh cpu branch_mod branch_modules.py branch_cone2 branch_mod 9600 1524589
./run.sh cpu branch_sw0 branch_swap.py branch_cn3,branch_sw3,7 branch_f15,branch_sw15,7 branch_f16,branch_sw16,7
./run.sh cpu branch_pick branch_pick.py branch_sw3,0,1,2,6,11,30 branch_sw15,0 branch_sw16,0
BRANCH_CONE=1 ./run.sh cpu branch_test3 branch_refine.py branch_sw3_pick0,test3a,3,90,1 branch_sw3_pick30,test3b,3,90,1 branch_sw16_pick0,test16,16,90,1
```

## 局部二阶模型、非对称支撑与实际入瞳

运行前按主目录说明编译 librays.so 与 libwave.so。这里额外编译的两个临时动态库通过字符串定位波前例程与实光线例程中已有的发射坐标和隐式瞄准导数输出，不改动原追迹器与评测器。每次调用均从源码编译，生成 branch_launch.so 和 branch_aperture_tangent.so。两者无需加入归档。

```bash
./run.sh cpu branch_hess branch_shape.py branch_cone2 branch_cn3 branch_f15 branch_f16
BRANCH_N=8 BRANCH_M=9 ./run.sh cpu branch_hess89 branch_shape.py branch_cn3 branch_cone2
BRANCH_CONE=1 BRANCH_APEX=.0006 ./run.sh cpu branch_vertex branch_vertex.py branch_cone2,branch_vertex2 branch_cone9,branch_vertex9
./run.sh cpu branch_invariant branch_invariant.py branch_cone2 branch_cone9 branch_cn3 branch_cn5 branch_f15 branch_f16 branch_vertex2 branch_vertex9
./run.sh cpu branch_early branch_invariant.py edgemix2 edgemix9 ring3
./run.sh cpu branch_shapley branch_attribution.py edgemix2,branch_cone2,256 edgemix9,branch_cone9,256 branch_cone2,branch_vertex2,256 branch_cone9,branch_vertex9,256 branch_cone2,branch_cn3,256 branch_cone2,branch_f15,256
./run.sh cpu branch_shapley512 branch_attribution.py edgemix2,branch_cone2,512 edgemix9,branch_cone9,512 branch_cone2,branch_vertex2,512 branch_cone9,branch_vertex9,512
./run.sh cpu branch_pupil branch_pupil.py branch_cone2 branch_pupil 12000 271357
./run.sh cpu branch_expansion branch_aperture.py branch_cone2 branch_cn3
RMS_TIMEOUT=320 ./run.sh cpu branch_swell2 branch_sweep.py branch_cone2 branch_swell 0 .5 1 2.5 5 9 0
RMS_TIMEOUT=290 ./run.sh cpu branch_swell3 branch_sweep.py branch_cn3 branch_swell3 0 .5 1 2.5 5 8
```

branch_sweep.py 的末尾参数是千分之一单位的加权对数入瞳增量。正值施加约束，零值撤销约束。目标未能达到时，程序仍保留该步迭代记录，读者应同时核对目标、实际值及 slack。早期一次试运行曾生成与 Python 文件同名的动态库，导致导入失败，该次未生成数值结果。已改成上述独立名称。

## 分组复核及二次玻璃模型

以下 GPU 试验沿用上文导出的常量。进入新 shell 时需重新设定。branch_multimod.py 从各副模型读入不同光阑位置，在每一次比较中追加独立参考设计。

```bash
export WIDE_FULLSTOP=0 WIDE_DIST=.01935 WIDE_GAP=.05 WIDE_GUARD=.003 WIDE_STOP=.02 EFL=23.52015 FNUM=3.80005 RMS_TIMEOUT=115
SLOT=4 ./run.sh gpu branch_block branch_multimod.py branch_mod4,branch_block4,branch_cone2,587 branch_mod3,branch_block3,branch_cn3,560 branch_mod5,branch_block5,branch_cn5,990
./run.sh cpu branch_extract branch_extract.py branch_block4 branch_block3 branch_block5 branch_a3 branch_cp1
SLOT=4 ./run.sh gpu branch_guide branch_guidance.py branch_pupil branch_guide
BRANCH_CONE=1 ./run.sh cpu branch_release branch_refine.py branch_swell_4,rollback2,4,0,0 branch_swell3_5,rollback3,3,0,0
./run.sh cpu branch_joint branch_local.py branch_cn3
./run.sh cpu branch_trust branch_trust.py branch_cn3,branch_t3,8
BRANCH_CONE=1 RMS_TIMEOUT=270 ./run.sh cpu branch_pickfit branch_refine.py branch_t3_pick0,tk30,3,55,1 branch_t3_pick1,tk31,3,55,1 branch_t3_pick3,tk33,3,55,1 branch_f15,f15h,15,0,0 branch_f16,f16h,16,0,0 branch_block4_alt0,b40,4,0,0
BRANCH_CONE=1 RMS_TIMEOUT=330 ./run.sh cpu branch_soc3 branch_soc.py branch_t3_pick0,soc30,3,55 branch_t3_pick1,soc31,3,55 branch_t3_pick2,soc32,3,65 branch_t3_pick4,soc34,3,65
./run.sh cpu branch_joint2 branch_local.py branch_soc30
./run.sh cpu branch_trust2 branch_trust.py branch_soc30,branch_t4,8
BRANCH_CONE=1 RMS_TIMEOUT=350 ./run.sh cpu branch_soc4 branch_soc.py branch_t4_pick0,soc40,3,55 branch_t4_pick1,soc41,3,50 branch_t4_pick2,soc42,3,50 branch_t4_pick3,soc43,3,55 branch_t4_pick4,soc44,3,55
```

初次 branch_joint 命令还试过低阶附面光阑 branch_f15 的混合 Hessian，其几何块未通过正定性检查，该候选未进入二次搜索。用于最终设计的 cn3 和 soc30 均通过。试验 tk33 在初始球冠过陡时被剔除。

## 50.01 µm 同预算末段与紧公差对照

3+5 的手工识别名与文件名一一对应。branch_match43 由 branch_soc43 进入普通三阶段末段，branch_wcontrol 从与 w109 相同的 v2_109 出发。两者共同使用 34、36、28 次迭代上限。额外探索过程中使用过不同数量的初值与筛选，不能由此推断端到端搜索预算相同。

```bash
RMS_TIMEOUT=260 ./run.sh cpu branch_matched branch_same.py branch_soc43,branch_match43,0 branch_soc41,branch_match41,0 v2_109,branch_wcontrol,0 branch_soc30,branch_match30,0 branch_soc42,branch_match42,0
./run.sh cpu branch_recert branch_certify.py branch_match43 branch_match41 branch_match30 branch_match42 branch_soc30 branch_soc31 branch_soc32 branch_soc43 branch_soc41
./run.sh cpu branch_preview2 branch_bench.py branch_match43 branch_match41 branch_wcontrol
./run.sh cpu branch_rubin branch_grey.py branch_match43,branch_rubin43 branch_match41,branch_rubin41 branch_match30,branch_rubin30
BRANCH_CONE=1 RMS_TIMEOUT=380 ./run.sh cpu branch_rubinfit branch_soc.py branch_rubin43_1_0,grey431,3,90 branch_rubin43_6_0,grey436,3,75 branch_rubin41_1_0,grey411,3,85 branch_rubin41_6_0,grey416,3,75
RMS_TIMEOUT=320 ./run.sh cpu branch_trim branch_trim.py branch_grey411,branch_trim411,plain branch_grey431,branch_trim431,plain branch_match43,branch_trim43,plain grey204,branch_trimcontrol,plain branch_match41,branch_trim41,plain
SLOT=3 ./run.sh gpu branch_interfield branch_batch.py branch_match43 branch_match41 branch_wcontrol branch_trim411 branch_t4,branch_t4scan,branch_soc30,215 branch_t3,branch_t3scan,branch_cn3,523
```

第一次支撑复核采用 0.24/0.33 斜率，branch_match43 的外延区间下界不足 20 µm。已保留当时的日志。后续仅改变挡圈轮廓并在 3+5 分支默认使用 0.27/0.34。光学文件不变，最新结论以 branch_recert 与测得的支撑证书为准。最初的光线快速复查在半瞳上计算横向质心，导致 RMS 半径略有偏低。当前 branch_bench.py 已用全圆 16×64 个积分节点、主光线和 720 个圆周点重算，数据见 branch_preview2.log 与各 *_preview.json。
