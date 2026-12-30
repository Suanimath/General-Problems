# 第一题结构分支复现

[研究报告](R5AST.md)列出了固定光学条件、候选生成与实测口径。本目录的新增源码前缀为 `r5ast_`，同时依赖已有 `q4_cpu.py`、`q4_core.py`、`q4_tune.py`、`p4_bond.py`、`f4_kkt.cpp` 和第二组目录下的 [独立追迹](../../Optiland-Doublet/audit.py) 与 [资源保护器](../../Optiland-Doublet/guard.py)。

## 输入和工作区

选用当前仓库对应的本地 Python 环境，包含 NumPy、SciPy 及仓库已有的光学依赖。CPU 编译使用 g++ 的 C++17 和本机架构指令。原始处方、反读结果、目录与排除表均在当前实验目录中。[三色检验](runs/r5ast_lines.json)记录了输入 SHA-256。以该处方 JSON 和反读报告共同决定物理坐标，未对提交文件修改。物理角度、折射率、厚度等以报告中的记录为准。

程序在当前目录下以相对路径访问 `runs/`、`models/`。首次完整重算应在单独工作副本中进行，保留原有输入，排除仅针对本次研究的产物 `runs/r5ast_*` 与 `models/r5ast_*`。若选择已有产物的目录，[运行入口](r5ast_stage.py)直接跳过存在结束 JSON 的阶段，其余阶段会从各自的分块文件接续。分块签名包含依赖源码或二进制的摘要。若版本不一致，应另建副本从空白分块开始。

守护程序读取本机 Linux 温度、可用内存与 CPU 占用率，并通过 NVML 只读记录 GPU 状态。下列命令运行单个低优先级的 CPU 数值任务，不创建 CUDA 作业。主线正式验证使用未修改的 v2.1.0，不能用这里的筛选器替代。

## 命令

在 `A10-lens-design/Optiland-RMS/round3` 执行。下面的外层等待条件只限制任务开始时机，保护器在任务运行和暂停阶段持续生效。温度目录在不同主机上可能不同。

```bash
export P="$HOME/satellite/.venv/bin/python"
export RMS_CORE=20 RMS_TIMEOUT=25200 SLOT=11
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export RELEASE=$(echo /dev/shm/optiland.*/release)
export PYTHONPATH="$RELEASE:/tmp/rmsdeps:$(echo /tmp/opti-rms-n.*):$(echo /tmp/optiland-61*)"
unset DEVICE_RMS
run_rms_astigmatism_guarded() {
    local label="$1"
    shift
    while [ "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -lt 8200000 ] ||
          [ "$(cat /sys/class/hwmon/hwmon6/temp1_input)" -gt 71000 ]
    do
        if [ -e STOP ] || [ -e ../STOP ]
        then
            return 2
        fi
        sleep 3
    done
    "$P" ../../Optiland-Doublet/guard.py "$label" "$@" > "runs/$label.log" 2>&1
}
```

只有缺少原始 CPU 后端的独立副本需要先生成二进制。下列步骤分别使用仓库现有的 CPU 等价求导器和真胶合求导器。本轮实验直接使用已有二进制，新增的两个小型 C++ 导数核由各自的 Python 包装在保护器内编译。

```bash
run_rms_astigmatism_guarded r5ast_build_q4 q4_cpu.py build
run_rms_astigmatism_guarded r5ast_build_contact -c 'import p4_bond
p4_bond.build()'
```

逐次执行，各次确认退出状态后再进行下一项。实时温控中断时改用新的保护日志标签，阶段参数保持不变，以便继续已有的分块任务。

```bash
run_rms_astigmatism_guarded r5ast_repeat_1 r5ast_exact.py audit
run_rms_astigmatism_guarded r5ast_repeat_2 r5ast_stage.py checks,support,flux
run_rms_astigmatism_guarded r5ast_repeat_3 r5ast_stage.py air,walk
run_rms_astigmatism_guarded r5ast_repeat_4 r5ast_stage.py critical,inverse
run_rms_astigmatism_guarded r5ast_repeat_5 r5ast_stage.py zero,cross,fold,trade
run_rms_astigmatism_guarded r5ast_repeat_6 r5ast_stage.py bridge,front
```

## 数据读法与复核

- `r5ast_budget.json` 保存独立的五项分解和 16×64、32×128 两种光瞳，`r5ast_balance2.json` 保存先去场均值的逐面检查。早期 `r5ast_balance.json` 没有在逐面能量内积前去场均值，数值抵消稍大。两份的方向焦差分解一致。
- `r5ast_rank`、`r5ast_panel`、`r5ast_full`、`r5ast_end` 对应首轮的筛选、种子、几何优化与高精度复核。初期胶合读取的调试中，物理 S9 被合并后必须把 E5 的中心厚度转交给共享面。当前代码已修复，独立追迹与原始 CPU 目标互检通过。
- `r5ast_walk` 的 NPZ 使用试验、阶梯、引导或释放、坐标四个维度，`order` 给出原分支、控制路、玻璃组合编号、物理光阑与胶合标志。只有第二和第四阶进行释放，其余阶梯的第二个坐标槽是第一个的副本。`r5ast_walk_root000.json` 代表原玻璃、S6 光阑、保留气隙的八组延拓。每条曲线记录每级的有符号焦差、激活接触和无畸变附加项的 RMS。
- `r5ast_inc`、`r5ast_incArcs`、`r5ast_super`、`r5ast_follow` 分别检查入射导数、连续扫入射、直接选择高入射和强制超临界后释放。首次自测发现复用射线库读取光阑纵坐标时必须同时传入横坐标。已修正并做随机导数差分检查。
- `r5ast_all`、`r5ast_retrace`、`r5ast_conj`、`r5ast_conj_end` 为五档目录反解及真实几何对照。普通目录索引是 `q4_core.G` 的全表索引，严格三色共线检查中另有按折射率字典序排序的谱线索引，可按 `q4_core.catalogue` 还原。
- `r5ast_zero`、`r5ast_fractions`、`r5ast_cross`、`r5ast_fold` 检查零内光焦度和对合关系。`r5ast_trade` 在相同正机械余量下追踪独立光斑。`r5ast_bridge` 与 `r5ast_front` 比较穿越重根、切换胶合以及同时调整前后两组。报告中仅将已有完整数据的阶段列为实测。

所有 `x` 坐标均依照 `q4_core` 约定。若胶合标志为真，需先执行 `p4_bond.union(x, 8)`，再解包光焦度，物理处方合并共享面，去掉重复槽位。`r5ast_trials.prescription` 输出的是供独立追迹器读取的临时物理数据，其中旧玻璃名和旧通光半径字段不参与追迹。实际波长折射率来自坐标，机械半径通过 `r5ast_support.mechanics` 从真实光线重新计算。此对象不可作为提交文件。机械预筛中的负余量一律保留，独立重追分数也不代表原版裁判验证通过。


### 零截面外侧和计数复核

在上面各阶段已有数据的条件下执行以下命令。前者使用官方边缘光线的必要传播不等式，后者只汇总配对终点和对合种子的回归检查。

```bash
run_rms_astigmatism_guarded r5ast_repeat_snell r5ast_stage.py snell,stats,fold
```

早期对合坐标的直接浮点反演在靠近重根时未通过合成测试，改为相对锚点的展开后通过。正部光焦度的结论来自区间 Snell 约束，未依赖此浮点假设。广义 SPC 复现的单独流程见 [R5AST_SPC.md](R5AST_SPC.md)。

