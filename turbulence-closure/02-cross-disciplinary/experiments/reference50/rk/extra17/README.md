# 其余 17 个起点的长期参考

[执行登记](PLAN.md) · [扩展方案](../../../high_re/EXPANSION.md) · [前三个起点](../README.md) · [时间格式与缓存定义](../METHOD.md) · [线性稳定性核查](../STABILITY.md)

本目录只生成 Case 1 同时段 1024² RK4 参考，不积分闭合方程，也不以任何方法的成绩筛选起点。原 0、9、19 帧使用已有的完整归档。逐轨结果采用与原三帧相同的时间步、动力学和滤波定义。时间跨度 $0\le t\le 50$，$h=0.0005$，每 500 步即每 0.25 时间单位输出。所有数据为本地数值参考，初始帧来自公开文件。

[进度与有效轨道](data/summary.json)、[逐帧审计结果](data/summary.csv)和[签名清单](data/checksums.sha256)在独立核验后逐条发布。`pending` 列出尚未核验的编号，`failed` 保留未通过者。只对 `validated` 中的起点使用完整参考。后续配对不在本目录进行。

## 停止时的范围

2026-12-26 16:39:10 UTC 按要求停止。追加组按登记顺序完成第 4、14、2、7、12、17、1、10、5 帧，共 9 条、1809 个输出，无数值失败或告警，加原三条共 12 个可用起点。最后完成的是第 5 帧。第 15 帧在 39500 步、$t=19.75$ 保存了 80 个输出的本机检查点，未纳入完整结果。第 3、13、6、16、8、18、11 帧未启动。不能把已完成部分称作全 20 帧比较。

断点位于 `$work/reference50/rk/extra17/15-dns/resume.npz`，与同目录缓存一起留在本机。仅在需要恢复时按下方同一环境运行 `taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u extend.py`，会核对并跳过已确认的 9 条。归档中只含完整轨道的分壳谱和记录。

## 来源、输出和恢复

- [扩展程序](extend.py)直接导入原程序 `RK`、`Observe`、`advance`、`sample`、`summarize`、`Archive`，不改旧源码或存储路径。启动时逐一验证原三帧的完整签名和软件环境。一次仅有一个进程和 GPU 流，一套 cuFFT 计划供各轨顺序使用。每条从本帧原始涡量重新初始化，不继承上一条状态或监测值。
- 原生速度节点稳定指标、原生外带拟涡能比例及输出步的收支定义同[校验方案](../PLAN.md)。保留原生 1024² 网格、1536² 补零去混叠和相同投影。每条起点以六时刻前缀核验原始输入，与原 2000 步 AB2 前缀比较短窗过滤涡量相对差。这里两种时间离散存在预期偏差，初值应逐位相同。仅 $t=0$ 和 $0.25$ 进入长期数组。首 500 步沿用该前缀，不重复积分。
- `data/NN-dns.json` 存逐轨配置、精度、来源、诊断、峰值、警告和成本，`data/NN-dns.npz` 保存 `spectra`、`visible_spectra` 和 `native_spectra`。`data/NN-dns.complete.json` 在数据落盘后以原子替换发布，含永久文件与临时缓存的 SHA-256。`status` 和 `validated` 分开，数值失败与被告警的记录都不作为通过核验的参考。
- `$work/reference50/rk/extra17/NN-dns/` 单独保存 `visible.npy` 和 `filtered.npy`，完整形状均为 $(201,128,65)$ 归一化复双精度半谱，波数轴为 $[k_y,k_x]$。前者仅作方截，后者再乘 Gaussian 因子。`final.npz` 含末端原生状态和监测器。时长未满时，缓存的预分配空白不计有效样本。
- 在第 500 步和之后每 5000 步原子发布 `resume.npz`，收到 SIGTERM 时在当前采样区间末尾保存有效状态后退出。重启使用相同命令，先逐项核验已有的终态标记、签名和缓存，再恢复未完成轨道的最近检查点。恢复后只计已确认的步骤和成本。如果非正常中止丢弃了部分未确认时间，GPU 计时可能低估总开销。每帧累计事件时间计入进程存活期间同设备共享调度，不能代表独占算力。保留实际失败样本和空缺。
- [独立检查](audit_extra.py)不调用积分器或 GPU。核对文件、样本数量、原始状态、计时连续性、核函数来源、每层收支与稳定指标。在有缓存时，对全部粗场和最后原生状态进行实空间往返与完整复 FFT 共轭计数，并核对 0.25 时刻和原 AB2 缓存的差值。`max_sigma_bound` 是考虑网格点间峰值的冻结平流上界，只覆盖已采样状态，`uncovered` 为超出充分条件的样本数。
- [归档汇总](report.py)在单条核验后写入 `data/NN-dns.audit.json`，按预定顺序更新 `data/summary.csv`、`data/summary.json` 与 `data/checksums.sha256`。`max_short_diff` 是 6 个短窗时刻相对于另一积分器的最大过滤涡量相对差，`max_reconstructed_spectrum_error` 是从缓存重建谱与原记录的最大相对差。原始积分从未读取预测结果。

## 复现

使用[原环境](../METHOD.md)并从本目录执行。全新复算使用独立工作副本与空的本目录 `data/`，避免覆盖原归档。`$work` 下保留相同 `env/` 和 `dns/Case1-test.mat`，短窗 20 份六时刻归档缓存在[原短窗目录](../../../rollout/ARCHIVE.md)。沿用相同计算代码、软件签名和前三个起点的已核验结果。以下为本次命令，主机核号可以按设备调整。

```bash
export work=/path/to/work
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work/reference50/rk/extra17"
export CUPY_CACHE_DIR="$work/reference50/cupy" CUDA_CACHE_PATH="$work/reference50/cuda"
export TMPDIR="$work/reference50"
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u extend.py
```

逐条确认检查点、审计及发布的示例如下。最后两行独立复核已完成的九条，只需 NumPy 和标准库，不需要 GPU 或原始流场。

```bash
python -B audit_extra.py --cache "$work" --checkpoint 15
python -B report.py --cache "$work" --add 4
python -B audit_extra.py --frames 4 14 2 7 12 17 1 10 5
sha256sum -c data/checksums.sha256
```
