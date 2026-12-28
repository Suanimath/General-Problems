# 消色差双片第三轮的命令和判据

[结果](R3.md) · [第二轮的基础程序](R2_RUN.md) · [冻结依赖及原始评分](REPRODUCE.md)

## 先核对可提交的处方

从本目录运行。`E` 指向 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 的根目录，`P` 是安装其锁定依赖的 Python 3.12 绝对路径。以下命令独立于搜索代码。

```bash
export PYTHONPATH="$E:$PWD" RELEASE="$E" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum models/r3limit.optiland.json
"$P" "$E/challenge_evaluator.py" --challenge doublet models/r3limit.optiland.json >runs/recheck3.json
"$P" - <<'PY'
import json, hashlib, pathlib
a = pathlib.Path("models/r3limit.optiland.json")
assert hashlib.sha256(a.read_bytes()).hexdigest() == "8c8007ae5a26a7363d79c15f1a5d8a796a7ef2663aa974d746f668d35038c77b"
rep = json.load(open("runs/recheck3.json"))
assert rep["eligible"] and rep["official"] and not rep["violations"]
assert abs(rep["score"] - 0.004300572892960446) < 1e-12
print(rep["score"], 20*rep["score"]**.5, rep["paraxial"])
PY
```

本地最低分对应单个 [Optiland 文件](models/r3limit.optiland.json)。比对 [冻结评分报告](models/r3limit.report.json)、[直接运行命令行的结果](runs/r3limit_cli.json)和[独立几何追迹](runs/independent_r3limit.json)。本地程序的 `official` 表示环境和文件通过公开评价器的检查，线上名次由网站单独确定。实际已交的文件和搜索实验的固定参照各自保留，分别见 [r2edge](models/r2edge.optiland.json) 和 [r3focus](models/r3focus.optiland.json)。

## 搜索环境

在副本上运行。搜索使用已存的真实材料表、`runs/r2_qualify.json`、第二轮的候选和白化矩阵。重建这些输入见 [R2_RUN.md](R2_RUN.md)。`G` 指向单独的带 CuPy 的 GPU Python。Linux 机器需要支持 CUDA、NVML、温度传感器及 GNU C++17。CPU 程序中部分代数核验使用 SymPy，部分区间测试还要求 `longdouble` 有至少 64 位有效尾数。桌面上应选择实际可用的核号。以下 `guard.py` 是本机实验使用的低优先级、单工人配置。它会因整机负载、内存、温度、功耗或 `STOP` 文件而暂停或退出。GPU 作业通过同一把锁串行运行。日志中记录的是整机状态。

```bash
export CPU_PYTHON="$P" GPU_PYTHON="$G" RMS_CORE=21 RMS_DUTY=.17 RMS_TIMEOUT=36000
export NVIDIA_TF32_OVERRIDE=0
run_cpu_step() { DEVICE_RMS=cpu "$P" guard.py "$@"; }
run_gpu_step() { DEVICE_RMS=gpu "$G" guard.py "$@"; }
g++ -std=c++17 -O3 -fPIC -shared model.cpp -o model.so
run_cpu_step r2build r2_certificate.py build
run_cpu_step r3pupil r3_quadrature.py
run_cpu_step r3audit audit.py r3focus
run_cpu_step r3limitReaudit audit.py r3limit
run_cpu_step r3limitDist ../Optiland-Results/enclosure.py doublet/r3limit@1243 doublet/r3limit@1244
```

`RMS_DUTY` 是分段节流目标。正式计分使用冻结的 CPU 环境。GPU 仅用于搜索、微分和区间计算，使用双精度，禁止 TF32。CPU 上的重算分别用于核分、独立光学验证、符号计算和区间验证。区间库不使用 fast-math。计算实际时间随排队、机器和编译缓存而变，分数末位也可能受浮点归约次序影响。表中的时间预算试验应按程序内部的同机配对测试衡量。

## 驻点、小邻域和真实目录

```bash
run_gpu_step r3stationary r3_stationary.py
run_cpu_step r3verify -c "from verify import export; from audit import audit; export('r3focus'); audit('r3focus')"
run_cpu_step r3cert r3_cert.py
run_gpu_step r3gl8 r3_glass.py r3gl8 8 .00434
run_gpu_step r3tangent r3_tangent.py r3gl8
run_cpu_step r3cross r3_crosscheck.py r3gl8
run_cpu_step r3scale r3_scale.py r3focus r3scale 1
run_gpu_step r3focal r3_focal.py r3focal
run_cpu_step r3last r3_last.py r3focal
```

将入瞳采样表先从锁定环境导出。区间核验依赖几何文件的二进制浮点数及预先保存的坐标矩阵。若重建了处方或矩阵，所有下游结果也要按顺序重算。仅核查存档时可直接从 `r3_cert.py` 开始。

## 双片反解、末端光阑和离散选材

```bash
run_cpu_step r3split r3_split.py
run_gpu_step r3seedcheck r3_seed.py
run_gpu_step r3s0 r3_seed.py r3s0 0 12 1087 384
run_gpu_step r3s1 r3_seed.py r3s1 1 12 1127 384
run_gpu_step r3stune r3_tune.py r3stune 0 r3s0_seeds r3s1_seeds
run_cpu_step r3sscore r3_finish.py split
for r in 0 1; do
  for k in {0..7}; do
    run_gpu_step "r3rear${r}_$k" r3_rear.py "$r" "$k" 8 16
  done
done
run_cpu_step r3rearscore r3_finish.py rear
for arm in 0 1; do
  for side in 0 1; do
    tag="r3pol${side}_$arm"
    run_gpu_step "$tag" r3_soft.py "$tag" r3focus "$side" "$arm" 1500
  done
  run_gpu_step "r3polfit$arm" r3_tune.py "r3polfit$arm" 0 "r3pol0_${arm}_seeds" "r3pol1_${arm}_seeds"
done
run_cpu_step r3polscore r3_finish.py r3pol
```


## 近轴六响应和真实孔径的检验

[光学条件与限制](FIRST_PRINCIPLES.md)。`actual` 和 `projected` 的六响应固定值不同。二者各自覆盖特定的相等约束，不可以直接合并当作对自由曲率的界。`r3_samples.py` 额外从盒内取样检验。

```bash
for k in hamilton pencil dispersion triplet; do
  run_cpu_step "r3$k" "r3_$k.py"
done
run_gpu_step r3ideal r3_ideal.py
run_gpu_step r3conjugate r3_conjugate.py
run_cpu_step r3collimated -c "from r2_extended import extend; extend(); from verify import export; [export(k) for k in ('r3_collimated','r3_cubic_collimated')]"
for k in field response contour leaf; do
  run_cpu_step "r3$k" "r3_$k.py"
done
run_cpu_step r3branchinputs r3_branch.py prepare
run_gpu_step r3branch r3_branch.py
run_cpu_step r3spec r3_spectrum.py
for key in actual projected; do
  run_gpu_step "r3family$key" r3_family.py "$key" 1 12
  run_gpu_step "r3tube$key" r3_tube.py "$key" 1 3
  run_gpu_step "r3field$key" r3_scanfield.py "$key" 5
  run_cpu_step "r3resolve$key" r3_resolve.py "$key" 12
  run_cpu_step "r3close$key" r3_close.py "$key" 14
done
run_cpu_step r3remaining r3_remaining.py
run_cpu_step r3ledger r3_ledger.py
run_gpu_step r3gsamples r3_samples.py gpu
run_cpu_step r3csamples r3_samples.py cpu
for k in caustic sine boundary synth skew; do
  run_cpu_step "r3$k" "r3_$k.py"
done
```

## 由四目标反演真实几何

[公式和等预算比较](FOUR_TARGETS.md)。下列脚本分别实现代数条件检验、实根生成、对实际光束的优化、核分及片序对照。

```bash
for k in moments targets regular compat; do
  run_cpu_step "r3$k" "r3_$k.py"
done
run_gpu_step r3sexticgen r3_sextic.py gpu
run_cpu_step r3sextic r3_sextic.py cpu
run_gpu_step r3g6full r3_generate.py r3g6full 18 1 448
run_cpu_step r3validate6 r3_validate6.py r3g6full
run_gpu_step r3g6tune r3_tune.py r3g6tune 0 r3g6full_seeds
run_cpu_step r3g6 r3_outcome.py r3g6tune r3g6
run_gpu_step r3sign r3_signfit.py
run_cpu_step r3signverify r3_sign_verify.py
run_gpu_step r3match6 r3_match6.py
run_cpu_step r3matchverify r3_match6_verify.py
```

## 材料切换与计算预算

[理论与实测](MATERIAL_RESPONSE.md)。前期试验中的软约束允许少量越界，比较时以 `r3_fixed.py` 等重新固定焦距并核分的结果为准。隔离测试会复制指定材料和一份起点至临时目录，保留其输入散列。

```bash
for k in action chromaction transport; do
  run_cpu_step "r3$k" "r3_$k.py"
done
run_gpu_step r3exchange r3_exchange.py r2flint00 r3exchange
run_gpu_step r3exchangeR r3_exchange.py r3split1 r3exchangeR
run_cpu_step r3compare r3_compare.py r3exchange r3exchangeR
run_cpu_step r3adjcpu r3_adjoint.py cpu
run_gpu_step r3adjgpu r3_adjoint.py gpu
while read -r key tag out; do
  run_gpu_step "$tag" r3_implicit.py "$key" "$tag" 4 3
  run_gpu_step "scan$out" r3_residual.py "$tag" "$out"
done <<'LIST'
r2flint00 r3ifit r3iseries
r3split1 r3ifitR r3iseriesR
r2flint01 r3iTF r3iTF
r2finite r3iHO r3iHO
r3split0 r3iHK r3iHK
LIST
run_gpu_step r3screen r3_screenfit.py '' R
run_cpu_step r3compareif r3_compare.py r3iseries r3iseriesR
run_cpu_step r3fixed r3_fixed.py r3iseries r3iseriesR
run_gpu_step r3prof r3_profbase.py gpu
run_cpu_step r3proftest r3_profbase.py cpu
run_gpu_step r3benchmark r3_benchmark.py
run_gpu_step r3direct r3_direct.py
run_cpu_step r3official r3_official.py
run_gpu_step r3direction r3_direction.py r3iseries r3direction 8 3
run_cpu_step r3directioneval r3_direction.py eval r3direction
run_gpu_step r3isolated r3_isolate.py r3split0 r3isolated
run_cpu_step r3isolatedeval r3_isolate.py eval r3isolated
run_cpu_step r3metriccpu r3_metric.py cpu
run_gpu_step r3metricgpu r3_metric.py gpu
run_gpu_step r3compact r3_compact.py
run_cpu_step r3budget r3_budget_eval.py
run_gpu_step r3jet r3_jet.py
run_gpu_step r3hermite r3_hermite.py
run_gpu_step r3taylor r3_taylor.py 4
run_gpu_step r3parallel r3_parallel.py
run_gpu_step r3xfer6 r3_xfer6.py
run_cpu_step r3xfereval r3_budget_eval.py r3xfer6
run_gpu_step r3dense r3_dense.py
run_gpu_step r3latency r3_latency.py
run_gpu_step r3fast_latency r3_latency.py dense
run_gpu_step r3deadline r3_deadline.py
run_cpu_step r3deadlineeval r3_budget_eval.py r3deadline
run_cpu_step r3timing r3_timing.py
```

## 最后一个球面与共用传感器

[适用范围及两次独立分割](EXIT_SPHERE.md)。本节保持三个曲率不变，下一节释放第三个曲率。

```bash
run_cpu_step r3lastangle r3_lastangle.py
run_gpu_step r3merall r3_meridian.py 1 0 r3merall
run_gpu_step r3senall r3_sensor.py r3merall r3senall 1 17
run_cpu_step r3planar r3_planar.py r3senall
run_cpu_step r3exitproof r3_exitproof.py
run_gpu_step r3repeat r3_exit_repeat.py
run_cpu_step r3replanar r3_planar.py r3repeat
run_cpu_step r3reproof r3_exitproof.py r3repeat r3reproof
run_cpu_step r3exitaudit r3_exit_audit.py
run_cpu_step r3exitcheck r3_exit_check.py
run_cpu_step r3affine r3_affine.py
```

## 由射线反求整个后片

[推导与物理范围](REAR_INVERSE.md)。先对每隔 811 项抽取的一组做方法对照。两项重调的输出由锁定程序复评。`r3_hinge_check.py` 可对保存的任一同格式分割文件做独立直角坐标抽查。

```bash
run_cpu_step r3frontbox r3_frontbox.py
run_gpu_step r3hinge1 r3_hinge.py r3hinge1 811 14 0
run_gpu_step r3reconic r3_conic.py r3reconic 811 14 0 4 1 16
run_gpu_step r3reskew r3_skewbox.py r3reskew 811 16 4 4 6 16 0
run_gpu_step r3reskew2 r3_skewbox.py r3reskew2 811 24 4 4 6 16 2
run_cpu_step r3hingecheck r3_hinge_check.py r3reskew
run_gpu_step r3rearfit r3_rearfit.py
run_cpu_step r3rearfitlocked r3_rearfit.py eval
run_cpu_step r3rearinverse r3_rear_inverse.py
run_cpu_step r3rearcolor r3_rear_color.py
run_gpu_step r3rearquadcheck r3_rearquad.py test
while read -r tag key move; do
  run_gpu_step "$tag" -c "from r3_rearquad import run; [run('$tag'+str(i)+str(k),'$key',i,$move,k,4,512 if '$tag'=='r3qrC' and i==0 else 256) for i in range(2) for k in (0,1)]"
  run_gpu_step "${tag}fit" r3_qrfit.py "$tag" 256
  run_cpu_step "${tag}eval" r3_qrfit.py eval "$tag"
done <<'LIST'
r3qrA r3focus 0
r3qrB r3split0 0
r3qrC r3split1 0
r3qrD r3split0 1
LIST
run_gpu_step r3foldA r3_fold.py r3foldA 811 31
run_gpu_step r3forestA r3_forest.py r3forestA 811 0 1 26 11 1 1 1 1 0 .20 .006
run_cpu_step r3cap3 r3_cap3.py
run_cpu_step r3poly4 r3_polynomial.py
run_cpu_step r3poly6 r3_polynomial.py r3poly6 6 .20 .09 2
run_cpu_step r3region r3_region.py
run_cpu_step r3region4 r3_region.py r3poly4 r3region4 r3foldA r3foldA
run_gpu_step r3refcat r3_forest.py r3refcat 811 0 1 26 11 1 1 1 2 1 .20 .006
run_cpu_step r3regionref r3_region.py r3poly6 r3regionref r3refcat r3foldA
```


## 固定前片的目录分割和精确复核

目录按序号模 64 的余数分片。`r3_forest.py` 的两个分片参数为左闭右开，单个分片独立可重算。只执行首批时可把下方的 `end` 设为 24，固定前片的对照光谱组合由上一节的 `r3refcat` 单独处理。当前文件是否覆盖完整目录须检查 `complete` 字段。至少在判断完整覆盖前同时检查目录两端和实际读取的分片数。

```bash
end=64
setname="r3fixedset0_$end"
run_gpu_step r3catl0 r3_forest.py r3cat 64 0 "$end" 31 11 1 1 1 0 0 0 .006
run_gpu_step r3kernelhash r3_forest_audit.py source
run_cpu_step r3catcheck r3_catcheck.py "$setname" r3cat 64 0 "$end" 1
run_cpu_step r3exact r3_polyalts.py "$setname" r3exact 4
run_cpu_step r3auditset r3_forest_audit.py "$setname" r3exact "r3enclosed0_$end" 1
run_cpu_step r3testset r3_polycheck.py "r3poly$end" r3exact "$setname"
run_cpu_step r3fixedlimit r3_fixedlimit.py
run_cpu_step r3diverse r3_rearfair.py "$setname" r3diverse 12
run_gpu_step r3widefit r3_rearfit.py r3diverse r3widefit
run_cpu_step r3widefitEval r3_rearfit.py eval r3widefit
run_cpu_step r3widefitStat r3_rearfair.py summary r3widefit
run_cpu_step r3match90build r3_bridge90.py
run_gpu_step r3fit90 r3_rearfit.py r3matched90 r3fit90
run_cpu_step r3fit90eval r3_rearfit.py eval r3fit90
run_cpu_step r3fit90stat r3_rearfair.py summary r3fit90
run_cpu_step r3fit90report r3_bridge90.py report
```

`r3_catcheck.py` 根据每一层的分支方向与排除码复核原始配对及后代编号，重新汇总所有叶盒。`r3_polyalts.py` 在每个存活光谱对的物理坐标上算一个带余项的多项式，若同名文件已经存在会检查输入与算法散列后复用。需要全部重新构建时追加 `0 10000 0`。`r3_forest_audit.py` 以独立的三角矩阵逆公式逐一复核盒的包含关系，以整数多项式及有理数重放细分。`r3_polycheck.py` 另用扩展精度追迹抽查。早期的 `r3part*` 和 `r3alt*` 为试算，最终分析使用 `r3fixedset*` 和 `r3exact*`。

## 空气隙辛微分与厚度反解

[方法和实测](JUNCTION.md)。固定每个方法的后续光学优化步数和起点配额，保留选材本身的耗时。命令行 `124` 指第 1、2、4 段末的检查点，即 4、24、62 步。两组程序分别对三个和两个选材方法做相同精修。

```bash
run_cpu_step r3junction r3_junction.py
run_cpu_step r3contact r3_contact.py
run_cpu_step r3bridgecheck r3_bridge.py
run_gpu_step r3bridge_gpucheck r3_bridge_gpu.py test
run_cpu_step r3bend r3_bend.py
run_cpu_step r3line r3_line.py
run_cpu_step r3chord r3_chord.py
run_gpu_step r3incidenceprobe r3_incidence.py test
run_cpu_step r3icverify r3_incidence_verify.py
while read -r name key; do
  test "$name" = first && name=""
  run_gpu_step "r3mb${name}gen" r3_bridge_gpu.py batch "r3mb$name" "$key" 512
  run_gpu_step "r3mb${name}fit" r3_bridge_fit.py "r3mb$name" 3 512
  run_cpu_step "r3mb${name}grades" r3_bridge_fit.py eval "r3mb$name" 124
  run_gpu_step "r3ic${name}fit" r3_incidence.py "r3ic$name" "$key" 512
  run_cpu_step "r3ic${name}grades" r3_bridge_fit.py eval "r3ic$name" 124
done <<'LIST'
first r3split0
A r2flint00
B r2flint01
C r2finite
D r3split1
E r3match6_w0
F r3focus
LIST
run_cpu_step r3panels5 r3_panel_report.py r3panels5 mb,ic
```


## 从玻璃和几何重做实光线计算

以下命令沿用前文的环境、同一目录和温度监控。所有带 `_locked` 的最终结果由锁定环境从导出的独立文件求值。CPU 数值检查与 GPU 搜索分开执行。以下实验用到 `r3match6_w0` 等旧处方，目的为再现迁移和消融测试。无需已知镜头的隔离版本见下一节。

```bash
run_cpu_step r3shell r3_shell.py
run_gpu_step r3sweep r3_sweep.py
run_cpu_step r3hulls r3_hull.py
run_cpu_step r3support r3_support.py
run_cpu_step r3ordered r3_order.py
run_cpu_step r3orderedCheck r3_order_check.py
run_gpu_step r3phyEl0 r3_physical.py r3phyE r3match6_w0 0 64 0 64 0 8192
run_gpu_step r3phyEbest r3_physical.py polish r3phyE r3phyEbest 0 64 4096
run_cpu_step r3phyEbest_audit r3_physical_eval.py r3phyE 0 64 r3phyEbest 12
run_cpu_step r3phyE_rank r3_physical_rank.py r3phyE
run_cpu_step r3hullreplay r3_hull_replay.py r3phyE r3hullreplay
run_gpu_step r3phyRl0 r3_physical.py r3phyR r3match6_w4 0 64 0 64 0 8192
run_gpu_step r3phyRbest r3_physical.py polish r3phyR r3phyRbest 0 64 4096
run_cpu_step r3phyRbest_audit r3_physical_eval.py r3phyR 0 64 r3phyRbest 12
run_cpu_step r3phyR_rank r3_physical_rank.py r3phyR
run_cpu_step r3reverseplay r3_hull_replay.py r3phyR r3reverseplay
keys=(r3match6_w0 r3split0 r2flint00 r2flint01 r2finite r3focus r3split1 r3match6_w4 r3match6_w5)
run_gpu_step r3tour r3_tournament.py r3tour "${keys[@]}"
run_cpu_step r3tour_audit r3_tournament_eval.py r3tour "${keys[@]}"
run_cpu_step r3rimflux r3_rimflux.py
run_cpu_step r3perimeter r3_perimeter.py
run_cpu_step r3bergman r3_bergman.py
```

材料库、输入模型和预先约定的玻璃顺序均按字节散列校验。额外的计时数据 `r3exchange_recheck` 是后续重放。[文件恢复说明](MATERIAL_RESPONSE.md)列出未保留的两个分段时间。原 `r3exchange` 的两条分支时间不可用于统计，研究报告不以本次重放的时间填补。

```bash
run_gpu_step r3exchange_recheck r3_exchange.py r2flint00 r3exchange_recheck
run_cpu_step r3dispersion_fresh r3_replay_disp.py
run_cpu_step r3restore r3_restore_check.py
```

## 不以现成几何为输入的反解

```bash
run_cpu_step r3aplanat r3_aplanat.py
run_cpu_step r3mptest r3_meritpath.py
run_cpu_step r3mpscout r3_meritpath.py r3mpscout 16
run_cpu_step r3windows r3_gapwindow.py r3windows 16
run_cpu_step r3disp r3_aimcolor.py r3disp 16
run_cpu_step r3pivotCheck r3_pivot.py
run_cpu_step r3pivotScout r3_pivot.py r3pivotScout 16
run_gpu_step r3mpGpuTest r3_mp_gpu.py test
run_gpu_step r3mp r3_mp_gpu.py r3mp 8 01 012 01
run_cpu_step r3mp_audit r3_mp_eval.py r3mp 01 012 01
run_gpu_step r3pivotGpuTest r3_pivot_gpu.py
run_gpu_step r3pv r3_pivot_gpu.py r3pv 5 0123 01 01 4096
run_cpu_step r3pv_audit r3_mp_eval.py r3pv 0123 01 01
run_cpu_step r3coldSetup r3_cold.py r3coldSetup prepare
run_gpu_step r3cold r3_cold.py r3cold r3pv_000
run_cpu_step r3cold_audit r3_packed_eval.py cold r3cold r3coldBest
```

`r3mp` 的 `law=2` 以先前处方给定光线目标，仅作对照。`r3pv` 不含该组。`r3_cold.py` 构造只含匿名玻璃表与源代码的新目录。参数 `r3pv_000` 只控制搜索结束后的数组核对。R3 主程序需要的玻璃名称和索引不传入该子进程。

```bash
run_cpu_step r3curvedCheck r3_curved.py
run_gpu_step r3curvedGpu r3_curved_gpu.py
run_cpu_step r3orbitSeed r3_orbit.py r3orbitSeed 14
run_gpu_step r3orbit r3_orbit_gpu.py r3orbit 5 01 01 01 01 4096 1
run_cpu_step r3orbit_audit r3_mp_eval.py r3orbit 01 01 01 01
run_cpu_step r3stopflux r3_stopflux.py
run_cpu_step r3cubature r3_cubature.py
run_gpu_step r3fastCheck r3_fastpupil.py
```

## 同时释放八个几何自由度

```bash
run_cpu_step r3oct3 r3_oct.py r3oct3 3 .001 .01 16 0
run_cpu_step r3oct3proof r3_oct_proof.py r3oct3 109/200
run_cpu_step r3oct4t r3_oct.py r3oct4t 4 .0012 .012 16 1
run_cpu_step r3oct4tproof r3_oct_proof.py r3oct4t 1
run_cpu_step r3oct4w r3_oct.py r3oct4w 4 .0034 .034 16 1
run_cpu_step r3oct4wproof r3_oct_proof.py r3oct4w 457/500
run_cpu_step r3octVerify r3_oct_check.py r3oct3 r3oct4t r3oct4w
run_cpu_step r3alta r3_oct_alts.py r3alta r3oct4t 2 1 473365 481331
run_cpu_step r3altb r3_oct_alts.py r3altb r3oct4t 3 1 473365 482465
run_cpu_step r3couplet r3_couplet.py
run_gpu_step r3coupletPilot r3_couplet_gpu.py
run_cpu_step r3tmafull r3_tma.py r3tmafull 16
run_gpu_step r3tmaGpuTest r3_tma_gpu.py
run_gpu_step r3cp16 r3_couplet_gpu.py r3cp16 r3oct4t 1/16 1/16 1 0
run_gpu_step r3tm16 r3_tma_gpu.py r3cp16 r3tm16 32 1
run_cpu_step r3tm16_review r3_joint_audit.py r3cp16 r3tm16 8
```


## 积分节点下界、构造与光学复测

```bash
run_cpu_step r3minimal r3_minimal.py
run_cpu_step r3border r3_border.py
run_cpu_step r3class7 r3_class7.py
run_cpu_step r3direct7 r3_direct7.py
run_cpu_step r3sparse7 r3_sparse7.py r3sparse7 70
run_cpu_step r3exists7 r3_exist7.py
run_cpu_step r3pupilrules r3_pupil_rules.py
run_cpu_step r3sept r3_sept.py
run_cpu_step r3rulekit r3_rulekit.py
```

`r3_sparse7.py` 只为存在性检验生成数值初值。在不同平台上，同样的起点不一定选出逐位相同的根。验算已归档的解时保留 `runs/r3sparse7.json` 即可。`r3_pupil_rules.py` 只需 NumPy 就可以读出结果。

```bash
run_cpu_step r3mirror r3_mirror.py
run_gpu_step r3mirrorTest r3_mirror_gpu.py
run_gpu_step r3cp4 r3_couplet_gpu.py r3cp4 r3oct4t 1/4 1/4 1 0
run_gpu_step r3tm4 r3_tma_gpu.py r3cp4 r3tm4 32 1
run_cpu_step r3tm4_review r3_joint_audit.py r3cp4 r3tm4 8
```


## 三个视场一起积分

```bash
run_cpu_step kit_audit r3_kitcheck.py
run_cpu_step r3field3 r3_fieldrule.py
run_cpu_step r3fieldlower r3_fieldlow.py
run_cpu_step r3link5b r3_fieldrule.py r3link5b 5 8 32222,22231,23122,32131,22223,32231,32322,32223,33122 trf
run_cpu_step r3link7c r3_fieldrule.py r3link7c 7 12 45153,45161,45144,44353,44361,45252,45253,45154,45162,45152,44352,44253,44261,44244,45155 trf 45381
run_cpu_step r3interfield r3_fieldverify.py
run_cpu_step r3interfield_optics r3_fieldoptics.py
run_cpu_step r3jointkit r3_jointkit.py
```

只复核构造时沿用 `runs/r3link5b.json` 和 `runs/r3link7c.json`，跳过两条数值找点命令。重新找点用新目录和新的输出名。五位数分别表示轴上点数、1.5° 正负点对数及中线点数、3° 正负点对数及中线点数。最后对原始矩的雅可比和余项作有理数验证。


## 在相同的追迹预算内重新分配候选

```bash
run_gpu_step r3bankCheck r3_focusbank.py
run_gpu_step r3bankTrial r3_focusbank.py r3bank r3pv 657 000,103
run_gpu_step r3bankAll r3_focusbank.py r3bank r3pv 657 all
run_cpu_step r3bank_audit r3_bank_eval.py r3bank r3pv 657 all
run_gpu_step r3pakTrial r3_packed.py r3packed r3pv 3120 000,103
run_gpu_step r3pakAll r3_packed.py r3packed r3pv 012 all
run_cpu_step r3packed_audit r3_packed_eval.py r3packed r3pv 012 all
```

`r3packed` 的 3 号配置用原始算法重算先前两组，结果逐数组比对。0、1 号分别只改早期积分以及增加解析末段迭代，节省的追迹次数未用尽。2 号重新把光线配给更多候选。`r3bank` 的 5、6 号分别用 5 对和 6 对离轴对称点，7 号联合三个视场。重新运行时应保证三场积分验证及独立的原始 `r3pv` 组已经完成。

```bash
run_cpu_step r3raceFreeze r3_race.py freeze r3race
run_gpu_step r3raceRun r3_race.py r3race 0 32
run_cpu_step r3raceGrade r3_race_eval.py r3race 0 32
run_cpu_step r3raceReport r3_race_eval.py report r3race
```

后一组先保存候选种子、各组运行顺序和程序散列，按 0 至 31 号分别比较三个方案。使用同一张 GPU 和相同的节流参数。已有完整记录的组会按输入记录和文件散列检查后复用。计时比较另查 `runs/r3raceRun.csv` 中的资源停顿。若想重做计时，改用全新的输出名并保留原记录。



## 联合三个颜色的正权公式

```bash
run_cpu_step r3twelve r3_twelve.py
run_cpu_step r3spe5A r3_spectralrule.py r3spe5A 5 4 22020,22012,21212,12120,22021,21120,21121,12121
run_cpu_step r3spe7A r3_spectralrule.py r3spe7A 7 3 33232,33231,33132,33223,33131,33240,34032
run_cpu_step r3spe9A r3_spectralrule.py r3spe9A 9 2 45353,46161,45253,44353,45261,44261,44253
run_cpu_step r3spectrum r3_spectralcheck.py
run_cpu_step r3spectralOpt r3_spectraloptics.py
run_cpu_step r3twelveOpt r3_spectraloptics.py r3twelveOpt r3twelve C3
run_cpu_step r3cauchy r3_cauchy_rule.py
run_cpu_step r3cauchyOpt r3_spectraloptics.py r3cauchyOpt r3cauchy C5,C7,C9
```

保留 `r3spe5A.json`、`r3spe7A.json` 和 `r3spe9A.json` 即可跳过近似位置的搜索。`r3_spectralcheck.py` 重新验证原始方程。`r3_cauchy_rule.py` 使用挑战给定的三个波长，从第一组色谱坐标连续改变到波长平方倒数坐标，重新核验端点。重新求解时使用干净副本，初值搜索与延拓会拒绝覆写同名输出。

## 任意共用传感器位置

```bash
run_cpu_step r3sensor3 r3_focusshift.py
run_gpu_step r3cp1 r3_couplet_gpu.py r3cp1 r3oct4t 1 1 1 0
run_gpu_step r3mir1 r3_mirror_gpu.py r3cp1 r3mir1 48 1
run_cpu_step r3mir1_review r3_joint_audit.py r3cp1 r3mir1 8
```

第一条命令使用 `r3oct4w` 和 `r3oct4t` 已验证的坐标基与范围，重建允许任意像面的范围。后面三条测试 `r3oct4t` 全幅内不同玻璃的形状和调焦。后者的调焦变量仍与形状耦合。光瞳轨道包围需要 `r3mirrorTest` 已经完成。

## 调焦投影、光线分配和从匿名数据重建

```bash
run_cpu_step r3projective r3_projective.py
run_gpu_step r3projGpu r3_projective_gpu.py
run_gpu_step r3slopePilot r3_slope_compare.py r3slope r3bank5 000,103
run_gpu_step r3slopeAll r3_slope_compare.py r3slope r3bank5 all
run_cpu_step r3slopeGrade r3_slope_eval.py r3slope
run_gpu_step r3ladderPilot r3_ladder.py r3ladder r3bank7 000,103
run_cpu_step r3ascendBuild r3_finishcold.py build r3ascend
run_gpu_step r3ascend r3_finishcold.py r3ascend r3ladder 000 3 23567
run_cpu_step r3ascendGrade r3_packed_eval.py cold r3ascend r3ascendBest
run_gpu_step r3ladderAll r3_ladder.py r3ladder r3bank7 all
run_cpu_step r3ladderGrade r3_ladder_eval.py r3ladder
```


## 由局部单调性直接算出边界附近的处方

`r3limit` 与 `r3focus` 共用第二轮的小盒，输入为当前目录中的 `runs/r2_certexact.json`、锁定的积分节点和原处方。对已有的归档直接运行 `proof` 和 `device` 即可。在无 `models/r3limit.optiland.json` 的工作副本中，先执行 `run_cpu_step r3limitFile r3_limitpoint.py lens` 生成它，生成程序会拒绝覆盖已有镜头。

```bash
run_cpu_step r3limitBound r3_limitpoint.py proof
run_gpu_step r3limitDevice r3_limitpoint.py device
```

程序 `proof` 将两次到同一盒内极小值的差额作区间减法，并用长双精度逐点复算。`device` 另用 GPU 双精度的半圆对称网格复核，带 16 个径向节点、32 个半圆方位和 3 个零权检查点。实际提交前以文件加载后的锁定命令行报告为准。


## 预算缩减与独立运行

```bash
run_cpu_step r3raceSensitivity r3_race_sensitivity.py r3race
run_cpu_step r3spectrumPackage r3_spectrumkit.py
run_gpu_step r3colourCheck r3_colour_gpu.py
run_gpu_step r3colourAll r3_colour_gpu.py r3colour all
run_cpu_step r3colourGrade r3_colour_eval.py r3colour all
run_gpu_step r3quotaCheck r3_quota_gpu.py
run_gpu_step r3quotaAll r3_quota_gpu.py r3quota all
run_cpu_step r3quotaGrade r3_quota_eval.py r3quota all
run_gpu_step r3quarterAll r3_quarter.py r3quarter r3quota4n all
run_cpu_step r3quarterGrade r3_quarter_eval.py r3quarter
run_cpu_step r3compactBuild r3_quartercold.py build r3compact
run_gpu_step r3compactFresh r3_quartercold.py r3compact 000 23567 3
run_cpu_step r3compactGrade r3_packed_eval.py cold r3compactBlind r3qblindBest
```

使用保留的试算输入时，批处理读回完成的组并核对程序及文件散列。若要从头执行，使用单独的工作副本并保留输入依赖，避免覆盖原始耗时。单独程序包 `runs/r3compact_source.zip` 使用折射率匿名表和给定光瞳积分表。在主工程中把核验过的搜索结果写在 `runs/r3compactBlind.*`，与早期的紧凑结构试验 `runs/r3compact.json` 区分。三个联合积分表的独立重建和存在性检验包含在 `runs/r3spectrum_source.zip`。


## 同时减少反解次数与前向位置

```bash
run_cpu_step r3neighborHost2 r3_neighbor_eval.py scan 000,001,002,003,010,011,012,013,100,101,102,103,110,111,112,113
run_gpu_step r3neighborPilot r3_neighbor_gpu.py pilot r3neighbor 000,103
run_cpu_step r3neighborAudit r3_neighbor_eval.py pilot r3neighbor 000,103
run_cpu_step r3n8Freeze r3_neighbor.py r3n8
run_gpu_step r3n8Go0 r3_neighbor_gpu.py r3n8 0 16 >runs/r3n8Go0.log 2>&1
run_gpu_step r3n8Go16 r3_neighbor_gpu.py r3n8 16 32 >runs/r3n8Go16.log 2>&1
run_cpu_step r3n8audit r3_neighbor_eval.py r3n8 0 32
run_cpu_step r3n8result2 r3_neighbor_report.py r3n8
run_cpu_step r3n8time r3_neighbor_time.py r3n8
run_cpu_step r3filtertrace r3_filtertrace.py
```

`r3_neighbor_eval.py scan` 在主机上核对能生成多少可用的初值，不执行搜索优化。两组试运行不计入正式的 32 个起点。`r3n8_plan.json` 固定了种子、顺序、四个方案、两种预算与源文件的散列。每个完整条件保存四份输出和一份文件索引，经散列核对后可复用。需要重测耗时可改用新的输出名前缀。记录中的时间包含最初的方向生成和设备同步，不含文件读写与评分环境的复评。

```bash
run_cpu_step r3eightBuild r3_eightcold.py build r3eight
run_gpu_step r3eightCtrl r3_eightcold.py r3eight 0
run_gpu_step r3eightTest r3_eightcold.py r3eight 3
run_cpu_step r3eightCtrlEval r3_packed_eval.py cold r3eightA0 r3eightReplay
run_cpu_step r3eightTestEval r3_packed_eval.py cold r3eightA3 r3eightBest
```

本节后两次独立重建从折射率表出发，使用与试运行同一组参数。重新构建的匿名包在 `runs/r3eight_source.zip`。在原稿上重新运行需在单独工作副本里给两份输出留下空位，程序会拒绝覆盖已有结果。


## 任意共用传感器的完整材料排除

[区域与下界](JOINT_REGION.md)所用坐标依赖前面的 `r3oct4t`、`r3oct4w`、`r3sensor3`、`r3cp1`、`r3mir1_review`、`r3alta` 和 `r3altb`。最后一个命令还需要 `r3enclosed0_64` 和 `r3limit` 的局部检查。下面的第二至四条命令是基准小样本、独立主机核对和全目录 GPU 运行。分片参数左闭右开，可以分段算完 64 片。

```bash
run_cpu_step r3chartNarrow r3_chartcheck.py r3chart_ok
run_gpu_step r3dualCheck r3_axialdual.py
run_cpu_step r3dualHost r3_dual_verify.py
run_gpu_step r3dualGo0 r3_axialdual.py r3cp1 r3dual 0 64 64 48 1024
run_cpu_step r3freeAll2 r3_freealts.py r3free2 r3oct4t 2 1 474506 473365 481331 482465 493750 485861 529252 529253 529254 529255 529256 501611 484730
run_cpu_step r3freeAll3 r3_freealts.py r3free3 r3oct4t 3 1 473365 482465
run_cpu_step r3dualAudit1 r3_dual_audit.py r3cp1 r3dual 64 r3unbounded r3free2 r3free3
run_cpu_step r3chartAll r3_chartcheck.py r3chartAll r3unbounded
run_cpu_step r3limitRegion r3_limitjoin.py r3limit_region
run_cpu_step r3limitCombined r3_limitjoin.py r3limit_join r3unbounded r3enclosed0_64
```

材料编号来自实际分片里未被排除的材料。若从头运行后出现新的编号，`r3_dual_audit.py` 会在 `remaining` 中列出未决材料。只有 `complete` 为真、未决列表为空且两个核对程序通过，才能沿用全目录界。重新运行不会就地更新旧的散列索引，发布时需要用同一次计算从前至后重建相关索引。

## 拆开材料分层、光路迁移与计算分配

正式 32 条件的代码原文包含汇总阶段遗漏的标准库导入。上文用 `r3_neighbor_report.py` 在核对冻结文件散列后补入 `itertools`。`r3_neighbor_time.py` 读取同一前缀下的全部计时日志和 CSV。要重测壁钟耗时，使用新前缀和新日志，避免同时读取两次实验。第一次实验的中断记录是 `r3n8Go0.log`，在 `r3n8Go0try2.log` 中从完整组继续。

下方使用新的 24 组低阿贝数前置条件。六个方案的规则与顺序在 GPU 运行前分别写入计划。预热后每种方法独立求出初值，工作量相同，记录时间用于诊断。保留的组按散列核对后可复用。`audit` 逐组调用主机反解、冻结评分器和独立追迹。

```bash
run_cpu_step r3balanceFreeze r3_balance.py freeze r3balance
run_gpu_step r3balanceGPU0 r3_balance.py work r3balance 0 12
run_gpu_step r3balanceGPU12 r3_balance.py work r3balance 12 24
run_cpu_step r3balanceReview r3_balance.py audit r3balance 0 24
run_cpu_step r3balanceReport r3_balance.py report r3balance
```


## 第二面透射条件和新种子配对检验

先用上一节的 24 组原始结果定位失败。两种代数修正都用过其中一组的失败信息。它们与原第 5 种方法的比较仅供诊断。[光学推导和检验结果](OBLIQUE.md)给出首轮无效的判据。

```bash
run_cpu_step r3balanceTrace r3_balance_trace.py r3balance
run_cpu_step r3obliquity r3_obliquity.py
run_cpu_step r3refractFreeze r3_refract.py freeze r3refract
run_gpu_step r3refractAll r3_refract.py solve r3refract 0 24
run_cpu_step r3refractGradeAll r3_refract_eval.py audit r3refract 0 24
run_cpu_step r3refractReport r3_refract_eval.py report r3refract
run_cpu_step r3airFreeze r3_aircontact.py freeze r3air
run_gpu_step r3airGPU r3_aircontact.py solve r3air 0 24
run_cpu_step r3airGradeAll r3_refract_eval.py audit r3air 0 24
run_cpu_step r3airReport r3_refract_eval.py report r3air
```

下面固定 64 组新种子。两边按组内预定次序独立生成光路、优化和复评。首次失败的计算也收费。使用同一目录，低阿贝数玻璃在前。主结果只比较低于 0.00430065 的次数。若任何一组初值不足，则两种方法都记为未达标。预先固定的计划、两组数据以及每组复核输入的散列都在归档内。使用新前缀可重跑这 64 对。

```bash
run_cpu_step r3v64Freeze r3_blind64.py freeze r3v64
run_gpu_step r3v64Gpu0 r3_blind64.py run r3v64 0 32
run_gpu_step r3v64Gpu32 r3_blind64.py run r3v64 32 64
run_cpu_step r3v64GradeAll r3_blind64.py audit r3v64 0 64
run_cpu_step r3v64Report r3_blind64.py report r3v64
```

## 文件复核和完整归档

从归档直接复核时，先运行 `sha256sum -c SHA256SUMS`，再进入 `Optiland-Doublet` 设置环境。要原样保留核验过的文件，请用工作副本进行后续重算。核对提交包直接使用前文的命令行。下面第一条命令同时核对第 3 题的已交版、两个本地参照、6 对试算中最好的替代设计、83 对的两个结果、匿名重建的镜头及统一 90 对试验的六个组冠军。

```bash
run_cpu_step r3regrade r3_regrade.py
run_cpu_step r3airCLI r3_regrade.py r3airCLI r3balance5_2011_locked r3air5_2011_locked r3v64a5_0012_locked r3v64b5_0012_locked
run_cpu_step r3cost r3_costaudit.py
run_cpu_step r3eligibleIndex r3_eligible.py r3eligible
run_cpu_step r3eligibleCheck r3_eligible.py r3eligible verify
run_cpu_step r3telemetry r3_telemetry.py
run_cpu_step r3bundleAudit r3_bundle.py audit
run_cpu_step r3bundleFinal r3_bundle.py release
run_cpu_step r3bundleCheckFinal r3_bundle.py verify
```

`r3_eligible.py` 读取本地报告、检查处方与报告内容相符、重算评分公式并核对已有独立结果。它不为每个文件运行整套评测。`r3_regrade.py` 从 JSON 在独立目录运行公开命令行，两条命令各检查 13 和 4 份。`r3_telemetry.py` 归纳指定的整机监测样本，暂停时的记录频率较低，不能用行数估算占空比。记录中有资源保护触发和分片续算，未将暂停或未完成文件解释为优化失败。

`r3_bundle.py` 使用同级 `Optiland-Results` 中的提交上下文。输出 `Optiland-Doublet-R3.zip` 和外置散列。压缩包按相对路径保留源代码、文字报告、分片、评估文件、采样表、七个独立程序包和 `SHA256SUMS`，不包含 Python 环境、官方源码及大型依赖。命令在原始档案上核对冻结的文件指纹，新机器重算时与时间有关的元数据会不同。压缩包只用于研究复现，在比赛页面提交单个 `.optiland.json` 文件。


完整归档按研究数据范围选取文件。保留早期实验的两套索引 `r3priorEligible.json` 与 `r3priorTelemetry.json` 作为更新前的记录，最终结果使用 `r3eligible.json` 和 `r3telemetry.json`。压缩包排除临时分片、空文件、含主机路径的日志和一般的中断日志。用于中断计时核对的日志与已记录的反例单独保留。[两个旧脚本的恢复记录与计时缺口](MATERIAL_RESPONSE.md#旧实验的恢复与复算)也随包提供。`r3_bundle.py audit` 会核对数据索引、代码指纹、配对计划、原始数组文件、监控文件和文档的本地链接。`release` 在写入后逐项复读压缩包、核对 CRC 和 SHA-256，再发布到本地。外部散列可用 `sha256sum -c Optiland-Doublet-R3.zip.sha256` 复核。

