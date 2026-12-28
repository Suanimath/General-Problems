# 第二轮复核命令

[第二轮研究](SECOND.md) · [旧版复现说明](REPRODUCE.md)

## 只需核分

在本目录的副本中操作，保留原始结果用于比对。先按旧版复现说明安装 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 和冻结的数值库，设 `E` 为官方仓库根目录，`P` 为评分环境的 Python。只核分时无需编译本地追迹器。

```bash
export PYTHONPATH="$E:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum models/r2edge.optiland.json models/plane.optiland.json
"$P" "$E/challenge_evaluator.py" --challenge doublet models/r2edge.optiland.json >runs/reeval.json
"$P" - <<'PY'
import json
q = json.load(open("runs/reeval.json"))
assert q["eligible"] and q["official"] and not q["violations"]
print(q["score"], q["paraxial"])
PY
```

r2edge 的 SHA-256 为 `fe12906d555e57cc4b0bec307d37beaf3479ef07264a7e68261a716262923c1b`。独立全局坐标追迹可直接运行 `"$P" audit.py r2edge`。它读取已反解的表面、真实玻璃折射率、各面口径和光阑位置。

## 区间推导和二阶局部界

```bash
g++ -std=c++17 -O3 -fPIC -shared model.cpp -o model.so
"$P" r2_path.py
"$P" r2_official.py r2edge
"$P" r2_certificate.py build
"$P" r2_certificate.py r2_certexact 1.25e-6 2e-6 16
"$P" r2_tight.py
"$P" r2_check.py
"$P" r2_wave.py plane nominal alt11 alt6 track150
```

`r2_path.py` 用已保存的 plane 物理处方定义路径，导出 r2edge 的搜索状态并验证端点几何与导数区间。`r2_official.py` 才是导出原生文件并送交锁定程序的步骤。`r2_certificate.py` 默认在新计算的白化坐标下检查区间。线性代数库或 BLAS 实现可能造成特征向量符号和末位变化，原坐标矩阵位于 [r2_certexact.json](runs/r2_certexact.json)。使用 C++17、IEEE 754 基本运算和正确舍入平方根，不能启用 fast-math。`r2_tight.py` 需要 NumPy 的 `longdouble` 至少具有 64 个有效二进制位，实测为 x86-64 的 80 位扩展精度格式。该程序会先检查精度。

## 温控与环境

旧版资料中列出了 Python、CuPy、显卡和锁定依赖。CPU 评分后端由赛规指定。几何搜索与 GPU 补偿均使用双精度。GPU 使用同一把文件锁，并通过 `duty.py` 调节计算和空闲时间。单项作业的典型占空比设置为 0.40，严禁据此推断显卡瞬时利用率不会高于 40%。进入保护或排队时无有效迭代。以下是本机的单工人配置，复现实验时按实际 CPU 核和 CUDA 环境设置 `RMS_CORE` 与 `G`。本机的第二轮使用核 20，进程 nice 增加 15，BLAS 线程上限为 1。需要 Linux 温度传感器和 NVML。

```bash
export RMS_CORE=20 RMS_DUTY=.40 NVIDIA_TF32_OVERRIDE=0
run_cpu_step() { DEVICE_RMS=cpu "$P" guard.py "$@"; }
run_gpu_step() { DEVICE_RMS=gpu RMS_TIMEOUT=112 "$G" guard.py "$@"; }
```

上面的纯 CPU 核验命令也可按相同方式包在 `run_cpu_step` 中。实际执行时每次调用只运行一个工作进程。本机所有计算型任务均经过保护程序。CSV 第一行记录整机采样列，时间从取得排队锁后开始。一次 GPU 任务的队列等待时间不计入其 CSV 时长。

## 光程候选和实际光线搜索

第一批四阶光程扫描时 GPU 保护未放行，初值先用同源 C++ 标量实现，随后在 GPU 上做完整非线性优化。下列 `r2_native.py` 是额外的串行核对，它按自己的筛选日程保留不同的起点。它的结果没有合并到 GPU 批次中。

```bash
run_cpu_step r2_build_b r2_build.py
run_cpu_step r2_cgen0 r2_scalar.py r2cg0 0 -1 0 12 41798
run_cpu_step r2_cgen1 r2_scalar.py r2cg1 1 -1 0 12 49011
run_cpu_step r2_cpu0 r2_native.py r2cg0 r2cn0
run_cpu_step r2_cpu1 r2_native.py r2cg1 r2cn1
run_gpu_step r2_opt0b r2_search.py r2cg0 r2orb0
run_gpu_step r2_opt1b r2_search.py r2cg1 r2orb1
run_gpu_step r2_pg0 r2_batch.py r2pg0 0 6 63235
run_gpu_step r2_pg1 r2_batch.py r2pg1 1 6 73170
run_gpu_step r2_po0 r2_search.py r2pg0 r2po0
run_gpu_step r2_po1 r2_search.py r2pg1 r2po1
run_gpu_step r2_real0 r2_real.py r2real0 0 0 33897 100 0 1 2 3 4 5 11 31 41 51
run_gpu_step r2_real1 r2_real.py r2real1 1 0 33898 100 0 1 2 3 4 5 11 31 41 51
run_gpu_step r2_ron0 r2_search.py r2real0 r2ron0
run_gpu_step r2_ron1 r2_search.py r2real1 r2ron1
```

每个 0 / 1 分支分别为较低阿贝数玻璃在前或较高阿贝数玻璃在前。初值生成中的候选计数包含同一玻璃序列的多种几何提案。代码中 `r2_gen.cu` 同时由 CPU 和 GPU 使用，两个随机数生成器没有宣称输出逐个样本相同。早期 `r2_cgen` 日志中写作 cpu/gpu tests 的一项比较，实际是 C++ 标量与 NumPy 光程计算的比较，输出标签已修正。

## 玻璃响应和补偿

```bash
run_cpu_step r2_schur_test r2_curvature.py test
run_cpu_step r2_schur r2_curvature.py r2schur 4096 plane r2orb1_0 alt11 r2orb0_0
run_gpu_step r2_chsearch r2_search.py r2schur r2ch
run_cpu_step r2_profiles_b r2_profiles.py
run_cpu_step r2_compare r2_official.py r2back
run_cpu_step r2_holdseed r2_validate_material.py 384
run_gpu_step r2_holdgpu r2_match.py
run_cpu_step r2_holdcheck r2_validate_material.py check
run_cpu_step r2_startback r2_hinge.py recover r2ron0 11 r2backstart
run_cpu_step r2_hinge r2_hinge.py r2active 3072 r2backstart alt11 r2back
run_gpu_step r2_backgpu r2_search.py r2active r2bac
```

`r2_curvature.py` 记录真实光线残差的二阶变分，与仅保留 Gauss–Newton 项的结果比较。`r2_match.py` 只做等轮次的非线性计算，统计不包含构造不同预测模型的前置成本。保护参数和固定步数不保证用户设备与本机有相同墙钟时间。GPU 结果表示搜索时的光线估计或惩罚值，只有 `*.report.json` 和核分命令返回的合格官方结果才是比赛分数。

### 主动后焦距约束

```bash
run_cpu_step r2_getexit r2_hinge.py recover r2bac 11 r2exit
run_cpu_step r2_judgeexit r2_official.py r2exit
```

## 独立核对冻结材料库

```bash
run_cpu_step r2_fullcatalog r2_catalog.py
run_cpu_step r2_truecatalog r2_qualify.py
run_cpu_step r2_silicaseed r2_silica.py seeds
run_cpu_step r2_silicatest r2_silica.py sample
```

`r2_catalog.py` 按物理文件去重，并同时检查索引和消光系数。若使用熔融石英，`r2_extended.py` 把完整匹配的名称和三色折射率追加到本地进程的搜索数组末尾。旧版原料表和旧设计变量不发生变化。导出和评测时一律由 v2.1.0 自行重新解析真实材料。文件后缀 `*.optiland.json` 可直接交给正式评价器，无需扩展工具。

## 额外总长限制的工程对照

```bash
run_cpu_step r2_mini225 r2_track.py r2mini225 225 24
run_cpu_step r2_mini200 r2_track.py r2mini200 200 24
for t in 180 200
do
    run_cpu_step "r2_fit$t" r2_track.py "r2fit$t" "$t" 192
done
for t in 130 150 120 140
do
    run_cpu_step "r2_half$t" r2_short.py "track$t" "r2half$t" "$t" 44
done
for t in 120 130 140 150 180 200
do
    cp "models/track$t.json" "models/r2ref$t.json"
done
run_cpu_step r2_trackverify r2_official.py r2ref180 r2fit180 r2ref200 r2fit200
run_cpu_step r2_shortjudge r2_official.py r2ref120 r2half120 r2ref130 r2half130 r2ref140 r2half140 r2ref150 r2half150
run_cpu_step r2_statscheck r2_packages.py
```

较长镜筒的预测保留材料前 1,536 名，按材料预测和实际粗网格光线分别取前 192 名，合并去重后精修。较短镜筒上取材料前 1,024 名，在预测和实际光线两个序列中分别取 44 名。所有旧版处方另起名字重新导出，便于逐个比对同一总长上限，`r2_packages.py` 会先逐字节比对旧处方参数。上述命令按设计分组列出，不表示实际墙钟顺序。

## 两种有限色差比值的闭式生成

```bash
run_cpu_step r2_roundtrip r2_closure.py
run_cpu_step r2_pilotok r2_fcpilot.py
run_gpu_step r2color r2_batches.py finite chromatic silica
run_cpu_step r2_fccheck r2_fccheck.py
run_cpu_step r2_tunequartz r2_tune.py r2silicafit r2quartz 6
run_cpu_step r2_tunefc r2_tune.py r2fcfit r2finite 6
run_cpu_step r2_qjudge r2_extended.py r2_official.py r2quartz r2finite
```

`r2_batches.py` 一次只做参数表中明确指定的任务。若保护时间不足，程序不启动剩余步骤。已经落盘的结果可继续使用。例如只剩下石英搜索时，单独运行 `run_gpu_step r2_silica r2_batches.py silica`。每次锁内的最大墙钟预算为 112 秒。批量解析由 `r2_fcscan.py` 实现，`r2_closure.py` 共用同一组公式。通过几何检查后，每个初值先在两个共用像面上追迹，由光线斜率作一维投影，再按这个像面第三次计算初筛目标。正式评分沿用每个设计保存的唯一像面。

`r2_queuecheck.py` 仅供本机并发排队管理。某些短 CPU 检查在本机 GPU 任务尚未拿到互斥锁时运行。该辅助脚本在本机 GPU 保护日志出现时退出，让出计算资源。顺序复现可直接运行上面的命令。

## 片序、胶合与光谱松弛

```bash
run_gpu_step r2latentok r2_batches.py relax project
run_gpu_step r2atlas1_0 r2_atlas.py r2atlas1_0 1 0 3 16
run_gpu_step r2atlas1_1 r2_atlas.py r2atlas1_1 1 1 3 16
run_gpu_step r2atlas1_2 r2_tail.py both
run_cpu_step r2_joincheck r2_join.py
run_cpu_step r2_revjudge r2_extended.py r2_official.py r2reverse
run_cpu_step r2_testbond r2_interfaces.py cement
run_cpu_step r2_testgap r2_interfaces.py middle
run_gpu_step r2_bondgen r2_interfaces.py cement r2bond 723158 36
run_gpu_step r2_gapgen r2_interfaces.py middle r2mid 835669 36
run_gpu_step r2_bondpol r2_extended.py r2_search.py r2bond r2bondfit
run_gpu_step r2_gappol r2_extended.py r2_search.py r2mid r2midfit
run_cpu_step r2_interfacevalid r2_interfacecheck.py
run_gpu_step r2_conditional r2_metric.py r2cond 288
run_gpu_step r2_conditionfit r2_extended.py r2_search.py r2cond r2condfit
run_cpu_step r2_matchpair r2_variants.py matched
run_cpu_step r2_spherical r2_variants.py slots
run_cpu_step r2_sphjudge r2_extended.py r2_official.py r2bond6 r2bond15 r2bond16 r2bond8 r2air1 r2air2 r2air4
run_cpu_step r2_paircompare r2_extended.py r2_official.py r2pair01 r2pair02 r2pair03 r2pair04 r2pair05
run_cpu_step r2_families r2_flint.py
run_cpu_step r2_familyjudge r2_extended.py r2_official.py r2flint00 r2flint01 r2flint02 r2flint03 r2flint04
```

若 `r2_tail.py both` 提示延后，先执行 `run_gpu_step r2extra r2_tail.py extra` 再执行 `r2_join.py`。三个大分片用旧目录配对，第四批为新增材料与全部旧光谱的组合。胶合、片间与材料投影都保存优化前的索引和几何量。`r2_extended.py` 只扩展本地搜索数组，核分仍使用评测器自带的材料解析。

## 固定入瞳与自由共用像面的区间证据

```bash
run_gpu_step r2_boundverify r2_boundgpu.py 0.00001 0
run_gpu_step r2_compverify r2_boundgpu.py 0.00001 1
run_cpu_step r2_derfinish r2_boundder.py 0
run_cpu_step r2_dercomp r2_boundder.py 1
run_cpu_step r2_matcov r2_supportcheck.py r2_unmoved
run_cpu_step r2_compcov r2_supportcheck.py r2_compensated
```

第二个数值参数是材料变换标志。取 0 保持七个尺寸中心不变，取 1 按 d 线每面光焦度及约化厚度守恒重新定出尺寸中心。两种模型均已在内存中载入扩展目录。所有输入处方尺寸和光谱取实际二进制浮点值，区间半宽取十进制有理数。GPU 采用向上和向下舍入的双精度内建运算，CPU 复核使用 `nextafter` 扩张。核函数调用的 CuPy 选项禁止隐式乘加收缩。光瞳为固定 16 环 × 64 方位角。索引核查要求无遗漏、无重复，并重算全部待定项。计算结果指向实数几何模型，与官方浮点评分两者分别保留。

## 光谱和视场延拓

```bash
run_gpu_step r2_shape240 r2_tensorseed.py r2shape 773531 192
run_gpu_step r2_tensorcheck r2_tensor.py r2shape r2trial100 joint 128
run_gpu_step r2_pathfixed r2_tensor.py r2shape r2fixed fixed
run_gpu_step r2_pathjoint r2_tensor.py r2shape r2joint joint
run_gpu_step r2_pathmodes r2_tensor.py r2shape r2modes modes
run_gpu_step r2_pathpupil r2_tensor.py r2shape r2pupil pupil
run_cpu_step r2_aperturestudy r2_balcheck.py fixed modes pupil joint
run_cpu_step r2_diverse_seed r2_follow.py diverse r2wide
run_cpu_step r2_conserve_seed r2_follow.py preserve r2transport
run_gpu_step r2_widestudy r2_follow.py gpu r2wide fixed joint
run_cpu_step r2_diversecheck r2_follow.py analyze r2wide fixed joint
run_gpu_step r2_trfixed r2_follow.py gpu r2transport fixed
run_gpu_step r2_trjoint r2_follow.py gpu r2transport joint
run_cpu_step r2_transportcheck r2_follow.py analyze r2transport fixed joint
run_cpu_step r2_parityeval r2_parity.py plane r2edge r2pair01 r2pair02 r2flint00 r2reverse r2finite r2quartz
```

每一组的 GPU 控制与实验使用完全相同的初值顺序。CPU 复核使用原始追迹器，恢复目标孔径、视场和三色权重。统计阈值见 `r2_balcheck.py`。原始参数保存在 `models/r2shape.npz`、`models/r2wide.npz` 和 `models/r2transport.npz` 中。

## 延拓对照的正式样本与汇总

```bash
run_cpu_step r2_physicsmodes r2_trajectory.py modes
run_cpu_step r2_widesample r2_trajectory.py select r2wide r2case
run_cpu_step r2_trajectorydata r2_trajectory.py r2 r2wide r2transport
run_cpu_step r2_casejudge r2_extended.py r2_official.py r2casewina r2casewinb r2caselossa r2caselossb
run_cpu_step r2_moref r2_finite.py
run_cpu_step r2_morev r2_checks.py
run_cpu_step r2_morec r2_collect.py
run_cpu_step r2_moreall r2_all.py
run_cpu_step r2_finalcounts r2_ledger.py
run_cpu_step r2_img_order r2_figure.py
run_cpu_step r2_img_lengths r2_plot_packages.py
```

图表依赖 librsvg、Cairo 和 Noto Sans CJK SC。重新绘图不改变表中数值。`r2_scope.py` 根据预先保存的 [首轮文件清单](runs/r2_firstfiles.json)和第二轮文件名隔离其他研究分支。复核包自带此清单，直接运行上面的命令即可。`r2_scope.py` 的独立入口用于从首轮压缩包首次构建清单，不属于复核步骤。

## 扩大原有两个机械尺寸区间

```bash
run_gpu_step r2_largephys r2_boundgpu.py 0.0005 0 all 500
run_gpu_step r2_largecomp r2_boundgpu.py 0.0001 1 all 100
run_gpu_step r2_largeverify r2_supportgpu.py finish
run_cpu_step r2_large_cov0 r2_supportcheck.py r2_unmoved500 1
run_cpu_step r2_large_cov1 r2_supportcheck.py r2_compensated100 1
```

两个后缀分别表示 500 nm 和 100 nm。验证过程中保留原 10 nm 的全部结果。GPU 首先将直接下界小于 0.00455 的候选全部提取，再验证七个方向的导数。CPU 从原始光谱复算候选集合，对较弱下界与均匀抽取的若干条目另外执行相同几何的中心值区间检验。

## 独立归档

```bash
run_cpu_step r2_bundlecheck6 r2_bundle.py check
run_cpu_step r2_bundlefinal r2_bundle.py
```

第二个命令生成 `Optiland-Doublet-R2.zip`，压缩后再逐文件比较 SHA-256。压缩包不含二进制动态库、运行环境或其他轮次的新工作。仓库主页会引用同期其他研究，因此本独立包内使用已核实哈希的首轮历史说明，在前面增加第二轮导航。原仓库的实时 README 保持不变。若只需核验已解压文件，在解压目录执行 `sha256sum -c SHA256SUMS`。在重跑脚本前先核验，重跑会改变日志和部分数值文件。
