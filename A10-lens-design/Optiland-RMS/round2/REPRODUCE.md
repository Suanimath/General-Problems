# 复核与重放

## 单文件官方复核

使用干净的 Python 3.12 环境，从本目录执行。先把 RELEASE 设为评测器本地目录的绝对路径。网站使用的 tag 是 [v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0)，解引用后的 Git 提交为 7edc3fcfa29b8baab002d2a647a8ab275b66bb17。

```bash
export RELEASE="$PWD/../../rms-evaluator-v2.1.0"
git clone --branch v2.1.0 --depth 1 https://github.com/optiland/challenges-eval.git "$RELEASE"
python -m pip install -r "$RELEASE/requirements-lock.txt"
python "$RELEASE/challenge_evaluator.py" models/bassarab.optiland.json --challenge rms --output /tmp/bassarab-recheck.json
python check_results.py
PYTHONPATH="$RELEASE" python check_import.py
```

第一条评测命令不需要 CUDA、C++ 或本项目优化器。预期 M 为 4.551692221134883e-5，eligible 和 official 为 true，violations 为空。Optiland 在无穷远物面和像面记录 Infinity。官方示例也使用这种表示，转换为网站存储的字符串后，发布版导入器仍读取相同物理参数。check_results.py 只读已有分数并生成汇总，不重新追迹。

本地 API 初次判分使用 [评测器提交 9276cf3](https://github.com/optiland/challenges-eval/tree/9276cf30d26a7f38df0ac9a89e07c323e60e23fa)，发布版 CLI 另行复核。两次报告逐项相同。使用 [Optiland 固定提交](https://github.com/optiland/optiland/tree/61f096bbf038b29a19681aabda5a061bf839b40c)，源码和目录 3,889 个文件的摘要为 5a8a03cfbda3392360375865a6483d752edf80711a9edd46bbedb084b6fde603。本地 Python 3.12.3，参考环境测试版本 3.12.14，NumPy 2.5.4 和 SciPy 1.18.1。评测器返回 engine.mismatch 为空。

## 独立物理与 MTF

以下程序会重写同名测试输出，建议在解压后的副本中复算。使用 g++ 13.3、单线程 BLAS。独立几何追迹无需 Optiland。衍射计算调用发布版，要求 NumPy 后端。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python physical_check.py bassarab lah52 bright
python window.py bassarab lah52 bright
PYTHONPATH="$RELEASE" python diffraction.py 100 128,256 bassarab lah52 bright best
```

## 从现有 GPU 检查点继续

搜索环境使用 Linux、NVIDIA RTX PRO 4500 Blackwell、驱动 580.178.04、Python 3.12.3、CuPy CUDA 12.x 13.6.0、NumPy 2.1.3、SciPy 1.18.1。另设独立虚拟环境，令 GPU_PY 指向该环境的 Python，SCORE_PY 指向上述评测环境的 Python。保持共享目录下的相对路径。编译和运行示例如下，标签 replay 不会覆盖推荐文件。

```bash
export SLOT=11 RMS_CORE=20 RMS_DUTY=.45
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs models
"$SCORE_PY" guard.py compile_trace build.py
"$SCORE_PY" guard.py compile_signed signedbuild.py
"$SCORE_PY" guard.py compile_fine finebuild.py
"$SCORE_PY" guard.py compile_reserve reserves.py build
"$SCORE_PY" guard.py compile_band etendue.py build
DEVICE_RMS=gpu "$GPU_PY" guard.py bridge_replay bridge.py replay_front pmk psk qs1
DEVICE_RMS=gpu "$GPU_PY" guard.py scan_replay fullscan.py bridge_1 replay_scan
RMS_CORE=21 "$SCORE_PY" guard.py polish_replay dense.py models/altbasin_0 models/replay
RMS_CORE=21 PYTHON="$SCORE_PY" PYTHONPATH="$RELEASE" bash fine.sh replay
DEVICE_RMS=gpu "$GPU_PY" guard.py paired_replay paired.py
```

每个命令从归档中的确切中间解出发，便于分段隔离数值差异。全链重放时可根据输出标签和玻璃名称把 bridge_1 换成 replay_front 的对应解，把 altbasin_0 换成 replay_scan 的对应解。GPU、驱动、线性代数库和排序相等时的顺序都可能影响名次。最重要的验收是按原文件独立判分。历史 npz 不统一，常见字段 z 是几何参数，I 是在 glass.json 中按插入顺序索引的玻璃编号，c 是当段的代理量。不同阶段含不同网格与罚项，不能直接当作比赛 M。

CPU 和 GPU 分别限在一个逻辑核上驱动或精修，按机器选择实际可用核号。guard.py 需要 Linux hwmon、/proc 和 NVML。设定低优先级，GPU 作业使用互斥锁，显存池上限 6 GiB。约每 0.45 秒采样，根据 CPU 温度、整机利用率、剩余内存、GPU 温度、功率及滑动占用率暂停或恢复。CPU 达 80°C、GPU 达 68°C 或剩余内存不足 6.25 GiB 等条件会暂停相应作业。工作目录下放置 STOP 会结束受控任务。duty.py 在提交 CUDA 运算的间隙等待，占空比目标不等于瞬时利用率上限。

[监测数据](resources.json)列出 GPU 搜索子集与所有监测器的整机记录，不能分摊到进程。GPU 搜索子集的 3,639 个样本中，GPU 利用率均值 42.54%，95 分位 72%，短峰 100%，GPU 最高 57°C、最高功耗 97.95 W。CPU 利用率均值 26.01%，短峰 97.6%，最高 79°C。存在其他任务、暂停间隔和时间重叠。保留所有监控 CSV，不以简单求和推断 GPU 小时。

阶段中曾出现直接加大气隙导致 SLSQP 未收敛、早期独立追迹选择球面根失败，以及一条无效光谱记录。检查点与日志予以保留。后续改用逐档间距跟踪和胶合组，修正求根的数值分支并重做物理复核。无效光谱已列入 excluded.json。所有结论以最终报告和独立复核为准。
