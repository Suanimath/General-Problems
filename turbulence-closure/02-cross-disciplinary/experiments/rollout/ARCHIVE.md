# 归档与复算

[回到留出结果](README.md) · [先导结果](TRAINING.md) · [计算协议](HOLDOUT_PLAN.md) · [补充核查](CHECKS.md)

## 数据和版本

输入来自 [Zenodo 17173020](https://zenodo.org/records/17173020) 的 `Case1-test.mat`，SHA-256 为

```text
fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe
```

`Omega` 数据集维度为 $(1024,1024,20)$。读取最后一个下标的第 0 至 19 帧，按原始第一维为 $x$ 转置到 $[y,x]$。仅用每帧的初值重新积分，各自的后续物理时间从零开始。绝不把第 $i+1$ 帧看成第 $i$ 帧的真值。原始数据与全场快照不随本目录分发。

提交 `faac7e4` 固定了模型、数值求解器和两种预算。获准执行时按[计划](HOLDOUT_PLAN.md)选用六个共同输出时刻的过滤平均动能谱误差作主指标。运行驱动 `holdout.py` 在执行阶段加入。`input.json` 记录其自身及所有冻结代码的 SHA-256、输入文件 SHA-256、数据版本、帧号、物理场与初谱的 SHA-256。这里的数组散列以连续内存、原生小端 float64 或 complex128 为准。谱数据是按网格面积归一化的二维实 FFT 半谱。轨道标识 `id` 为 `[setup, info]` 经排序键、紧凑 JSON 和末尾换行后的 SHA-256。测试成绩以此标识配对，所有预算复用同一条新生成参考。

原 CPU 运行环境为 x86-64 Linux、Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1、h5py 3.16.0、双精度 FFTW 3.3.10、GCC 13.3.0。测试使用 pytest 9.2.0，绘图使用 Matplotlib 3.11.2。系统需要 `cc`、`libfftw3.so.3`、`taskset` 和 `flock`。C 编译参数见 [native.py](native.py)，本地共享库 SHA-256 为 `a40384bc8da2bc09157091a0b03a9b26a1cd212663f0711e171ef5efa06c694b`。编译器、CPU 指令集和 FFTW 实现可能改变末位，跨机器比较用数值容差。单个 CPU 推进进程只绑定一核，FFT、BLAS 均单线程，CPU 4 与 6 分别处理偶、奇帧，nice 值为 3。

## 只查归档

在本目录运行。`audit_holdout.py` 和 `stress.py` 只需 Python 标准库，正式汇总要求全部 20 个完成标记。`--partial` 只检查已有的完整帧，不产生挑选子集的榜单。测试与绘图另需前述依赖。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/tmp/mpl"
python audit_holdout.py
python stress.py
python -m pytest -q -p no:cacheprovider test_solver.py test_archive.py test_holdout.py
python figures.py
```

- `holdout/frame_NN/input.json` 和 `dns.json` 分别是输入指纹、细参考轨道和统一过滤后的全部壳谱、工况统计、采样末步收支。`field_stack_id` 为六份过滤场组成的连续 complex128 堆栈的 SHA-256，在不同闭合和预算的 `ref_id` 中重复记录。
- 每帧另有 `{ngm4,ngm6,visible,band}_main.json` 和 `{ngm4,visible,band}_work.json`。表内同一帧、同一预算的结果使用相同参考。`ngm6_main.json` 同时对应两种预算。每个 JSON 包含六个观测时刻的壳谱、内积、误差、总量、运行时间和失败状态，band 另记每步约束检查次数、系数截断次数和部分时刻的具体系数。
- `complete.json` 在每帧所有文件完成后写入，包含九个原始结果文件的 SHA-256 和进程峰值 RSS。`holdout/tables/` 全部派生自这些 JSON。采样末步的 `*_resolved` 与 `*_sgs` 取步前状态，`*_nl_step` 取实际离散推进的非线性项与中点状态，含义见[数值方法](METHOD.md)。
- [frames.csv](holdout/tables/frames.csv) 给出每个比较的原值和成本，`reused_ngm6=1` 表示复用。[summary.csv](holdout/tables/summary.csv) 给出相同预算四法共同完成的帧上各指标分布。[paired.csv](holdout/tables/paired.csv) 取 band 减对照，[pair_summary.csv](holdout/tables/pair_summary.csv) 按此定义给出配对差、胜平负和去掉一帧的变化。误差越小越好，涡量相关 `cc` 越大越好。`percent_decrease` 是均值之比算出的下降百分数。
- [reference.csv](holdout/tables/reference.csv) 汇总参考指纹、初值量、运行与收支。单步耗时及总量见 [costs.csv](holdout/tables/costs.csv)、[runtime.json](holdout/tables/runtime.json)。`cpu` 为 CPU 进程时间，`gpu` 为 CUDA 事件时间，`wall` 为同步推进的墙钟时间。`total_wall` 另含循环诊断和部分初始化，不代表完整进程历时。`accumulated_wall_per_lane` 只加和该进程已记录的循环时间，两个并发进程的时长不可简单相加用作用户等待时间。
- [errors_over_time.csv](holdout/tables/errors_over_time.csv) 给出五个非零时刻的逐帧误差，对应均值见 [time_means.csv](holdout/tables/time_means.csv)。[robust_frames.csv](holdout/tables/robust_frames.csv) 和 [robust_summary.csv](holdout/tables/robust_summary.csv) 汇总[补充核查](CHECKS.md)，其中 `mean_minus_oracle` 取本方法误差减去逐帧三个其他方法的最小值后求均值。

## 设备交接

试验进行中按要求将已通过核验的路径迁移到 GPU。第 0 至 9 帧已在 CPU 完成，正在推进的第 10、11 帧各自在 CPU 写入 `complete.json` 后停止对应进程。停止只发生在整帧边界，已保存分数保持不变，没有跨设备传递中间状态。剩余八帧由单个 GPU 进程按第 19、12 至 18 帧的顺序逐帧运行。每个初值的参考和全部闭合总在同一设备上积分。偶数通道退出前打印了下一轮的帧号 12，未启动其积分或改写归档。两个 CPU 日志各有六次 DNS 启动，两次退出状态 143 对应完成标记发布后按计划发送的 SIGTERM。原始设备记录和每帧清单摘要见[交接清单](holdout/transfer.json)和[进度日志](holdout/progress.txt)。

- 迁移依据为[短窗八条路径交叉核验](../gpu/validation.json)，源 CPU 档案为第 0 帧。六个共同输出时刻的参考涡量相对差最大 5.91e−14，七条预测的最大值 2.79e−15。此核验只控制这组软件和窗口下的算法一致性。后续 GPU 帧均使用相同的求解器源文件、CUDA 图和双精度计算。
- [接入脚本](gpu_holdout.py) 直接调用已核验的 [integrate](../gpu/reproduce.py)，按同样的初始化、次序、步长和时刻打分。额外记录输入、版本、校验来源、设备时间、监测步数及缓存，支持单条轨道完成后续算。GPU 使用 NVIDIA RTX PRO 4500 Blackwell、PyTorch 2.11.0+cu130、CUDA 13.0、NumPy 2.5.2。输入、采样诊断和归档在主机完成，主机辅助进程限于 CPU 4、6，只用一张设备。
- `gpu_s` 计 GPU 事件之间的历时，`cpu_s` 计单线程 CPU 程序用于积分的进程时间。计时方式、初值子集和机器负载均不同。`costs.csv` 与 `runtime.json` 按设备分别统计，设备不同的行不能据此宣称某个倍数的加速。GPU 的 `executed` 包括同步前已发出的步数，`attempted` 是失败首次出现的步号或正常完成的步数。
- `tmp/holdout/<id>.npy` 在本地保存按 `(6,128,65)` 排列的复谱，索引 0 是共同的过滤初值，整栈和各层均有校验值。有缓存时执行 `python audit_holdout.py --verify-cache`，额外按物理场和完整复频谱核对全部采样谱。原始 JSON 自身足以复算窗口误差、复核场误差和内积的一致性。

## 从原始数据重算

```bash
CPU0=4 CUDA_VISIBLE_DEVICES=0 GPU_PYTHON=/path/to/cuda-python bash reproduce_holdout.sh /path/to/dns
```

最后一个参数是包含 `Case1-test.mat` 的目录。后续新计算统一使用已核验的 GPU 路径。脚本要求与本次核验相同的 GPU 型号、PyTorch 和 CUDA 版本，以免把其他组合当成已验证。若要在另一设备验证，先参看[独立 GPU 说明](../gpu/README.md)。`GPU_PYTHON` 指向具备上述 PyTorch、NumPy、SciPy 和 h5py 的解释器，当前 `python` 用于生成报告与运行归档测试。可将 `CPU0` 改为本机允许的核号。这条命令会在 `tmp/.replay/` 创建独立副本和单个 GPU 进程，保留已有结果。日志在 `tmp/.replay/rollout/tmp/holdout/gpu.log`。原始 CPU 设备记录保持原样。新运行完成时脚本会核验本机参考快照、重建表格和图，并与原先 160 行配对分数按绝对误差 2e−12 或相对误差 1e−8 比较。

**中断续算。** 重复相同命令即可。写入使用同目录临时文件、刷新后原子替换。已完成的 DNS 仅在本机临时 `.npy` 与指纹一致时复用。各 LES 按整条预测保存，未完成者从共同起点重算。已有完成标记时先校验版本、数据和文件摘要，再跳过该帧。GPU 每条轨道需整段完成才可复用。旧 CPU 进程曾每 400 步另存 DNS 的前一状态和当前状态，若中断可由前一状态重建 AB2 历史，合成场上的冷启动复核见[测试](test_holdout.py)。本次设备交接未使用任何未完成的 CPU 轨道。
