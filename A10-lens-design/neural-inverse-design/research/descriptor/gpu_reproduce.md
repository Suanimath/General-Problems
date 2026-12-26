# 复跑双高斯 GPU 对照

从 `descriptor` 目录执行。先读[原版账本](reproduction.md)、[比较协议](gpu_protocol.md)和[像面扩展](focus_envelope.md)。仅此目录的双高斯算例属于这轮复现。研究期间的 CPU 检查点和开发演算不用于初始化正式 GPU 搜索。

## 运行环境

使用全新的 Linux 单卡环境。上游采用[作者公开版本](https://github.com/AntKirill/CameraLensSimulation/tree/9cf0d2594c870baa43856a856d46bbc146c2ce12)，只读。下面的 `RUN` 使用绝对路径，目录内避免空格。`DG_CPUS` 换成该机器可以使用的两个 CPU 编号，原版与自研必须一样。两个程序按先后次序在同卡执行。

```bash
export RUN="$(mktemp -d)"
export LDG="$RUN/CameraLensSimulation" GG="$RUN/jobs" DG_CPUS=20,21 DG_GPU_INDEX=0
git clone https://github.com/AntKirill/CameraLensSimulation.git "$LDG"
git -C "$LDG" checkout --detach 9cf0d2594c870baa43856a856d46bbc146c2ce12
python3.12 -m venv "$RUN/venv"
export LDGPY="$RUN/venv/bin/python"
"$LDGPY" -m pip install -r "$LDG/requirements.txt" -r gpu_requirements.txt
export PYTHONPATH="$PWD:$PWD/../joint_design:$PWD/../cooke:$LDG"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sh build.sh
"$LDGPY" ld_inputs.py
"$LDGPY" check_scheduler.py
mkdir -p "$GG"
```

实际运行使用已有的作者 Python 3.12.3 环境，用独立的包目录加入 CUDA 插件、CuPy、NVML 和 greenlet。驱动库与 CUDA 12.8 动态库复用本机安装的同版本，通过 `LD_LIBRARY_PATH` 载入。`gpu_requirements.txt` 和 `gpu_run.sh` 给出合并安装时的相同版本与启动方式。`libdg.so`、`libbundle.so` 等为本仓库 C++ 库，主要用于独立单测和小型近轴计算。自研正式光学搜索启用 `lock_host`，会拒绝 CPU 的实光线入口。CPU 仍负责随机数、pycma、SciPy、几何参数转换、近轴矩阵、排序、SVD 和小型约束二次规划。

## 单卡资格测试

每行是独立的前台实验，先等待上一行正常完成。任意一行失败都应保留其日志，排查后在新的运行目录重试。生产实验的输入与输出使用新名称，避免覆写存档。只有 `gpu_run.sh` 的第一个参数是监督日志名称。除 `gpu_joint.py` 自行接收输入输出组外，其余由启动器自动传入同名输出目录。

```bash
bash gpu_run.sh de de_reference.py
"$LDGPY" gpu_records.py de "$GG/de" data/MYDE "$GG/de"
bash gpu_run.sh pairS gpu_ldg.py --mode pair --dispatch serial --tape
bash gpu_run.sh pairC gpu_ldg.py --mode pair --dispatch cohort --tape
"$LDGPY" gpu_records.py author "$GG/pairS" data/MYS
"$LDGPY" gpu_records.py author "$GG/pairC" data/MYC
"$LDGPY" gpu_records.py compare "$GG/pairS" data/MYC "$GG/pairC"
bash gpu_run.sh q check_gpu.py
bash gpu_run.sh trace gpu_diagnostic.py data/MYDE
"$LDGPY" - <<'PY'
from base_dg import *
ref=read(DATA/'DG32/subset.json')
save(Path(os.environ['GG'])/'fixture/candidates.json',{k:ref[k] for k in ['DG06_35','DG31_38']})
PY
bash gpu_run.sh wave gpu_verify.py "$GG/fixture/candidates.json"
"$LDGPY" gpu_qualification.py "$GG/q" "$GG/trace" "$GG/wave" "$GG/fixture" data/MYQ
```

`--tape` 仅在短试保留每个候选向量。大规模 `cohort` 自动存储每一批输入的摘要与所付分数。程序读取 CUDA 数组的设备和 dtype 并做同步，运行中 `gpu.json` 保存分段计数，最终计数在 `finished.json` 正常生成后使用。禁止将 CPU 的 `LD01/cache.npz` 或任何未经核验的付费记录用于新实验。与历史数值的一致性检验由运行结束后的独立脚本完成。

## 作者基准与联合分支

```bash
bash gpu_run.sh full415 gpu_ldg.py --mode full --seed 20260415 --dispatch cohort
"$LDGPY" gpu_records.py author "$GG/full415" data/MYORIG
"$LDGPY" gpu_records.py split data/MYORIG data/MYPR
bash gpu_run.sh alt415 gpu_joint.py MYJOINT MYPR --method left --version v5risk
bash gpu_run.sh audit415 gpu_verify.py data/MYORIG/champion.json data/MYJOINT/champion.json
"$LDGPY" gpu_compare.py data/MYORIG data/MYPR data/MYJOINT "$GG/alt415" "$GG/audit415" data/MYPAIR
```

短预算另用 `--mode full --gens 2 --cap 100000`。`--cap` 是每个固定描述符的搜索上限。`gpu_joint.py --cap` 则指自研分支的更小导数上限，两者含义不同。每个留出种子采用新的整套名称和自己的首代。任何一个种子的处方都不能复制到另一个种子。

`gpu_guard.py` 使用项目内文件锁，仅暂停或终止本次命令启动的进程组。要主动停止，在日志目录建立名为 `STOP` 的空文件。中止不算正常结束。开发原版于持久化机制实现前跑完。正式留出须打开 `--journal`。只有同版本、同参数、同设备与绑定的完整合作退出，才可用 `--continue-from` 指向该任务的日志目录，向一个**新的**监督目录写入。先核实上一个任务 `usage.json` 的状态 75 和 `journal_stop.json`，排除停止信号及设备问题后，沿用原参数，追加 `--continue-from "$GG/full416"` 并更换标签，例如 `full416r`。收据以最终正常退出的一段为入口，依赖所有之前的日志。通过 `gpu_records.py author` 检查跨段计数与输入输出的一一对应关系后再做切分。无证明的回放不能进入正式对照。联合分支的 `--resume` 只用于调试。


## 同一作者轨迹的较小截点

完整操作后，可在有辅助资源记录的代边界取截点。例如从完整的 `data/MYORIG` 取两代。

```bash
"$LDGPY" gpu_prefix.py data/MYORIG data/MYCUT2 2
"$LDGPY" gpu_records.py split data/MYCUT2 data/MYPR2
bash gpu_run.sh alt2 gpu_joint.py MYJOINT2 MYPR2 --method left --version v5risk
bash gpu_run.sh audit2 gpu_verify.py data/MYCUT2/champion.json data/MYJOINT2/champion.json
"$LDGPY" gpu_compare.py data/MYCUT2 data/MYPR2 data/MYJOINT2 "$GG/alt2" "$GG/audit2" data/MYPAIR2
```

`gpu_prefix.py` 从历史记录重建较短预算的全部离散抽样、种子、分配、更新、存档和实耗。只有前几代每次都跑足相同内层限额，才能切出整数倍截点。按代实测的 CPU 与墙钟覆盖实际工作区间，冷却据同一单调时钟区间扣除。`receipt.json` 中的启动参数以及 `hardware_cost.json` 中的整程遥测摘要仍属于来源运行，两处都有明确标识。不同预算下的同一种子存在重叠，不能增加独立样本数。开发对照 `GD00c` 的第一代可在临时新目录复查这一逻辑，预期 4096 次搜索、4224 次原值、59 次梯度。该小例只有两个描述符，无法用作联合分支的 25 个描述符起点。


## 成像与统计补充命令

完成主评测再作以下独立诊断。`$GG/fixture/candidates.json` 对应上文同一份控制镜头输入，并已经运行过 `gpu_verify.py`。

```bash
bash gpu_run.sh deriv gpu_derivatives.py
"$LDGPY" gpu_post.py derivatives "$GG/deriv" data/CHECK_D
bash gpu_run.sh psf_control gpu_psf.py "$GG/fixture/candidates.json" --fixture --fields 3
"$LDGPY" gpu_post.py psf "$GG/psf_control" data/CHECK_P "$GG/fixture/candidates.json"
bash gpu_run.sh boxes_control gpu_enclose.py "$GG/fixture/candidates.json" --fixture
"$LDGPY" gpu_post.py interval "$GG/boxes_control" data/CHECK_I "$GG/fixture/candidates.json"
bash gpu_run.sh arch_control gpu_archive.py --fixture "$GG/fixture/candidates.json"
"$LDGPY" gpu_post.py archive "$GG/arch_control" data/CHECK_A "$GG/fixture/candidates.json"
```

对已提交的两份冠军和双方全部提交的档案。

```bash
winners=(data/MYORIG/champion.json data/MYJOINT/champion.json)
bash gpu_run.sh image415 gpu_psf.py "${winners[@]}" --fields 21
"$LDGPY" gpu_post.py psf "$GG/image415" data/PSF415 "${winners[@]}"
bash gpu_run.sh enclosure415 gpu_enclose.py "${winners[@]}" --max-cells 12000000
"$LDGPY" gpu_post.py interval "$GG/enclosure415" data/BOX415 "${winners[@]}"
bash gpu_run.sh census415 gpu_archive.py --pair data/MYPAIR
"$LDGPY" gpu_post.py archive "$GG/census415" data/ALL415 data/MYPAIR/paired.json
```

`gpu_post.py` 的设备比对默认使用本机开发首代已归档的 `data/GD02first/check.json`。在其他机器上复跑需要先设 `export DG_POST_DEVICE=data/MYORIG/receipt.json`，指向新研究自己的完整开发基准，不能把新设备的时长算进现有硬件组。上下游既有档案的比对始终需要相同设备。

冻结一个开发版本或多个预算各自的开发版本，核对留出分支，最后逐预算分别汇总。切勿把同一初值的不同预算、校准变体或重复处方计作多个独立种子。

```bash
"$LDGPY" gpu_panel.py freeze data/LOCK.json data/MYPAIR data/MYPAIR2
"$LDGPY" gpu_panel.py gate data/LOCK.json data/MYPR416
"$LDGPY" gpu_panel.py panel data/LOCK.json data/PANEL data/MYPAIR416 data/MYPAIR417
"$LDGPY" gpu_ledger.py "$GG" data/COSTS/labels.txt data/MYCOSTS --complete
```

`gpu_ledger.py` 读每个前台任务的原始 `usage.json`、`telemetry.jsonl` 和 `hardware.json`。第二个参数为两列文本，第一列是监督目录名，第二列是实验类别。`--complete` 会拒绝未结束或未分类的记录。另行复跑时按实际名称另建两列清单。

复用同一开发基准进行消融时，每次仍在该次监督进程评分两侧的 F 冠军。`gpu_verify.py` 在该进程的 `audits` 下写入本次测量，在各冠军目录的 `gpu_audit` 下只保留首次完整验证。除进程耗时与 CUDA 事件耗时以外，重测结果要求逐项相同。`attest.json` 按组名、处方标签、输入摘要和进程号关联二者。`gpu_compare.py` 独立核对两份记录和本次实际调用总量。若某次一次性审计多组，同一个验证费只在总账中计一次。每份配对报告都会注明其所属整次审计的用量。
对照程序会给每次联合分支加计实际使用的三份本地库的编译费。本机采用 `data/LD01m/build.json`，复跑机在执行 `sh build.sh` 后可用 `taskset -c "${DG_CPUS%%,*}" "$LDGPY" run_joint.py MYBUILD --build-only` 在临时目录重复编译及校验，并设 `export DG_BUILD_CHARGE=data/MYBUILD/build.json`。仅启动编译，不产生光学搜索。

[两侧交互模型](cross_exchange.md)的校验命令如下。先作小矩阵检查，GPU 实验需在没有其他本项目 GPU 任务时单独执行。

```bash
"$LDGPY" check_cross.py data/MYCROSSALG --synthetic
bash gpu_run.sh cross_control check_cross.py
"$LDGPY" check_cross.py "$GG/cross_control" --publish data/MYCROSS
```

开发变体采用相同的 `gpu_joint.py`、`gpu_verify.py` 和 `gpu_compare.py` 命令链，各自更换目录名和 `--version`，`v2sec`、`v2chord`、`v3cross` 和 `v3zero` 均配 `--method left`。采用何种留出配置以冻结清单为准。

若外层监督器停止，先检查该运行的进程状态。仅在能够确认仍是本项目原始求解器、已暂停且脱离原父进程时，才可在相同环境及 CPU 绑定下使用 `gpu_rewatch.py`，参数依次为原版运行目录及其 PID。它不创建求解任务，也不会从旧记录生成模拟结果。监测交接情况按[预算协议](gpu_protocol.md)单列。研究总账涉及该例时使用固定依赖的 `"$LDGPY"`。

## 固定结果对照页

`"$LDGPY" gpu_view.py data/MYVIEW data/MYPAIR data/MYPAIR2` 读取一组或多组已核验的配对。它核对冠军、同一处方的原分和独立审计摘要，输出可离线打开的 `comparison.html`，并生成配对评分、逐视场数据、两侧 11 个面和分支用量的四个 CSV。首选项由命令顺序决定。切换实验只改变展示，不会重新优化。表中第六面为光阑，最后一个间距为像面到最后一个有光焦度面的距离。玻璃编号遵循作者从零开始的顺序。几何截面优先采用实际光阑，若该模型光线缺失则采用名义入瞳形状。组间隙采用抽样包络的放宽值，属于几何假设，不能作为装配合格证。


[压缩对偶排序](cone_exchange.md)与[互换试验](swap_test.md)的运行方式如下。`MYPAIR` 已经完成固定提交面审核。互换试验只作事后诊断。

```bash
"$LDGPY" check_cone.py data/MYCONEALG --synthetic
bash gpu_run.sh cone_control check_cone.py
"$LDGPY" check_cone.py "$GG/cone_control" --publish data/MYCONE
bash gpu_run.sh swap_control gpu_swap.py data/MYPAIR
"$LDGPY" gpu_swap.py "$GG/swap_control" data/MYPAIR --publish data/MYSWAP
```

默认的单卷复跑不需要调整路径。分盘时可用独立数据盘上的执行目录，复制源码、本地编译库、共同首代、发布的目录和求积文件，校验摘要和 `gpu_joint.code_id()`、`gpu_panel.measure_id()`。所有可写的实验数据、`GG`、临时目录、JAX、CUDA 和 CuPy 缓存必须实际落在数据盘上。`DG_SOURCE_ROOT` 指向受监视的原工作目录，`TMPDIR` 和 `CUDA_CACHE_PATH` 指向已建好的数据盘子目录。两侧执行同样的约束。每次训练启动前检查两个目录中的停止信号。若运行中改变后端、代码或硬件，比较程序应拒绝该次配对。


## 逐组复核计算量与选材变化

`gpu_effects.py` 只读已经完成的提交和计费文件。例如 `"$LDGPY" gpu_effects.py data/EFFECTS data/MYPAIR data/MYPAIR2`。对共同代全额收费，分别列出保守调用数、梯度包、实测 CPU 及墙钟。自研分支的时间含本地编译费且不扣自身暂停，基准分支只取方法阶段并扣除暂停。代数筛选次数也计入普通调用。表中 `minimum_joint_changes_from_prefix` 是对每一份共同代处方分别求半径符号和实际折射率的 Hamming 距离之和，再取最小值。若仅玻璃名称不同、三色折射率相同，该位置不计玻璃变化。阶段最低分使用所有提名结束后的作者重评分，不代表在线提前停止可以取得等同成绩。


运行 `"$LDGPY" gpu_lengths.py data/MYPAIR data/ALL415 data/TRACK415`，对档案全检中的双方施加相同的总长上限。每份总长都用各段长度之和重建，核对两份原冠军的传感器位置，不查询额外处方。


## 正式留出命令

本机在开发完成后，把三个预算的 `left / v5risk` 同时锁定在 [GLOCK](data/GLOCK.json)。冻结摘要覆盖算法、编译库、资格与评分，另将设备、开发记录和首代绑定。其他设备复跑需要在自己的代码检出目录和硬件上完成开发验证并按上节另存锁。各预算开发命令沿用上面的整代截取，换成相应代数和新的名称，冻结时一并列出。短预算主表均从完整原版轨迹截取。500 万的额外种子使用独立两代原版搜索。

```bash
# 先完成 415 以及两个截点，再执行冻结。这里示范完整规模。
export DG_POST_DEVICE=data/MYORIG/receipt.json
bash gpu_run.sh ref1 gpu_reference.py
"$LDGPY" gpu_reference.py "$GG/ref1" --publish data/MYREF
"$LDGPY" gpu_panel.py freeze data/MYLOCK.json data/MYPAIR data/MYPAIR5 data/MYPAIR2
bash gpu_run.sh full416 gpu_ldg.py --mode full --seed 20260416 --dispatch cohort --journal
"$LDGPY" gpu_records.py author "$GG/full416" data/OR416
"$LDGPY" gpu_records.py split data/OR416 data/PR416
"$LDGPY" gpu_panel.py gate data/MYLOCK.json data/PR416
bash gpu_run.sh j416 gpu_joint.py JO416 PR416 --method left --version v5risk
bash gpu_run.sh av416 gpu_verify.py data/OR416/champion.json data/JO416/champion.json
"$LDGPY" gpu_compare.py data/OR416 data/PR416 data/JO416 "$GG/j416" "$GG/av416" data/PA416
bash gpu_run.sh ar416 gpu_archive.py --pair data/PA416
"$LDGPY" gpu_post.py archive "$GG/ar416" data/AR416 data/PA416/paired.json
"$LDGPY" gpu_lengths.py data/PA416 data/AR416 data/L416
"$LDGPY" gpu_volume.py data/PA416 data/AR416 data/V416
"$LDGPY" gpu_richness.py data/R416 data/PA416
```

最后两条命令只读已成交的处方、GPU 原分及高度，不调用优化器或实光线。`gpu_richness.py` 使用本研究公开的 `GD00ref` 全精度阈值。每次复现另查 `MYREF`，若与之有出入须披露，不对已登记的阈值静默取整。完整的质量与多样性口径以及尺寸门槛见[预先写下的补充说明](gpu_supplements.md)。同一预算可按种子顺序传入多份配对。`expected_unique` 是在现有提交中均匀无放回抽取较小一侧的提交数时，达标描述符个数的期望。一个类别有 m 份达标样本，从 N 份中抽 K 份，其出现概率为 $1-\binom{N-m}K/\binom NK$。这是解释提交数差异的附表，不用于正式胜负，也不视作一次真实的新搜索。

开发期早期 `GARCH15` 等档案使用提交 `5f0545e` 中的 `gpu_archive.py` 和相应的严格归档检查。增加逐面高度输出后，`gpu_post.py` 仍要求代码摘要精确一致。旧归档没有逐面高度，请用旧版核验或在新版中单独重跑归档，不可把两份收据混合。`CUDA_VISIBLE_DEVICES="" "$LDGPY" check_supplements.py` 检验开发冠军的联合外径、空集、阈值边界和多样性计算。


## 无 GPU 机器的离线检查

在本目录执行 `python3 verify_gpu_release.py`。工具只用标准库，检查冻结配置、驱动与精度记录、各预算共用首代、逐任务收据、全部二次原分、十项费用上限与独立图像指标。它会自动读取本次冻结的开发及留出配对，跳过其他版本。若使用完整版，可追加 `--raw /解压路径/Optical-GPU/raw/gpu`，检验总账中各作业对应的遥测散列、原版工作器输入输出、各代批次的摘要和个数。带日志的运行额外校验每次设备调用的 FP64 输出、每个进程合计和所付次数。开发完整种子中的 24,999,927 个向量结果和 73 个搜索标量合计 2500 万。旧版只为标量保存计数，逐调用的原始标量和梯度从留出种子开始完整保存。

离线检查回答文件间是否自洽。它不运行光学求解器，也无法据此对最初运行的物理硬件做密码学证明。实际硬件证据来自当时的 CUDA 设备与 dtype 检查、同卡进程及监督记录。独立重做需要前述 CUDA 环境。

## 装调扰动

先执行 `CUDA_VISIBLE_DEVICES="" "$LDGPY" check_supplements.py`，验证成对坐标、像面距离和解析方差。执行 `bash gpu_run.sh stability416 gpu_stability.py data/PA416` 后，用 `"$LDGPY" gpu_stability.py "$GG/stability416" data/PA416 --publish data/ST416` 验收。此例要求 [GLOCK](data/GLOCK.json) 冻结的训练设置。`observed.json` 与 `design.json` 是原始审计，`samples.csv` 给出两份处方同一扰动编号的六项原分、成像和额外几何状态。见[假设](gpu_stability.md)。
