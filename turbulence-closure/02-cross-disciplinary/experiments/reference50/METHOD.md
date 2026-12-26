# 长参考的计算、核验和恢复

[返回结果](README.md) · [计算前方案](PLAN.md) · [配对核查口径](PAIRED_PLAN.md) · [短窗协议和来源](../rollout/METHOD.md)

## 数值约定和实现

使用 [Jakhar 等发布的数据](https://doi.org/10.5281/zenodo.17173020) 中 `Case1-test.mat` 的第 0、9、19 帧。输入的 SHA-256 为 `fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe`。逐帧核验原始涡量、归一化频谱和过滤初值，均与 [20 帧短窗归档](../rollout/README.md) 相同。每个初值各自从头推进。模型仅用于随后单独评分。

区域双周期 $[0,2\pi]^2$。频谱轴序为 $[k_y,k_x]$，归一化除以原始网格点数 $1024^2$，保留 $|k_x|,|k_y|<512$，删去零模。记 $q=k_x^2+k_y^2$，$\psi_k=\omega_k/q$，$\nu=1/20000$，$\alpha=0.1$，$h=0.000125$，$f=-4\cos(4x)$。对流 $A=\psi_x\omega_y-\psi_y\omega_x$。采用

$$
\omega_{n+1}=\frac{(1-\tfrac h2\nu q)\omega_n+
 h(\tfrac32 A_n-\tfrac12 A_{n-1}+f)}
 {1+h(\alpha+\tfrac12\nu q)},\qquad A_{-1}=A_0.
$$

[CUDA 核函数](dns.cu)和[图执行程序](engine.py)将每步写成四份导数补零、一次含四个逆实变换的 cuFFT 批处理、一个逐点差积、一次正变换、裁剪与推进。补零网格为 $1536^2$，正变换乘 $1536^{-2}$。涡量和 AB2 所需的历史非线性分别用两份设备缓冲区交替存储。复数双精度，内核编译关闭乘加融合。复用固定 cuFFT 计划和一个 CUDA 非默认流。每张图含 8 步，均回到同一缓冲区。图捕获和预热后重置初态、历史和监测器。每步检查所有频率上的谱峰值，保存首个非有限值或幅值超过 $10^4$ 的步号。输出时刻才同步主机，故失败步后可能已发出额外的图。`attempted` 和 `executed` 分别反映首个失败步和实际提交的终点，正常完成时相同。

每 $2000$ 步输出一次，含起点共 201 层。读取当前场与前一状态，以及本步和前一时刻的非线性。主机仅负责输入、常数、核验和采样诊断，正常推进中不逐步拷贝。每次输出都检查过滤后的动能和拟涡能是否超过各自初始值的 100 倍。计算 $A_n$、$\tfrac32 A_n-\tfrac12 A_{n-1}$，分别以原生步前状态和中点状态作离散内积，复用[原始收支定义](../rollout/run.py)。CFL 报告对应本求解器的步长，含最大速度的两个方向绝对值之和。

## 与已归档参考对照

提交 `389e07f` 固定本次积分源和[第 0 帧短窗核验](data/validation.json)。核验使用 2000 步、间隔 400 步输出，参考为原 CPU / FFTW 结果。六个时刻的最大相对过滤涡量差为 9.37e−16，最大绝对壳差为 8.88e−16，采样末步最大绝对收支残差为 6.22e−12。阈值分别为 1e−10、1e−11、1e−9。

第 800 步将状态、AB2 历史和监测器写盘。额外推进一张图留作对照，释放图和 FFT 计划，重建引擎并读回检查点。同样 8 步后，两份涡量状态、两份非线性和监测器逐位相同，留下两时刻的状态和历史摘要。重复的 8 步不计入正式 2000 步速度。`audit.py` 另经物理场往返和完整复 FFT 重新计数，六份原始可见谱与过滤谱的最大相对误差为 3.17e−16。正式轨道也在 $t=0,0.25$ 对照相同帧的短窗参考。试验只能核实该段窗口内的实现一致性，不能证明真解误差或步长、截断的收敛阶。

## 文件与检查点

- `data/NN-dns.json` 保存每个时间点的场摘要、原生场 `native`、截断可见场 `visible` 和过滤场 `filtered` 三组统计。`native_id`、`visible_id`、`field_id` 为各自归一化半谱按 C 连续内存排序、complex128 小端字节的 SHA-256。`native.outer_Z_fraction` 表示原生场中 $\max(|k_x|,|k_y|)\ge384$ 的拟涡能占比，区别于所有网格共用的 `z_hi` 所取的 $r\ge33$。
- `data/NN-dns.npz` 内 `spectra`、`visible_spectra`、`native_spectra` 依次对应过滤、仅截断和原生频谱。完整窗口的数组形状为 `(201, 2, 92)`、`(201, 2, 92)` 和 `(201, 2, 725)`。失败实录的首轴只含实际保存的层数，分别为 46、29、121。轴分别为输出时间、动能和拟涡能、四舍五入的径向波数。首壳为零模。`complete.json` 后缀的文件对谱和诊断分别签名。验证轨道在同一目录以 `validation` 命名。
- 临时场在 `$work/reference50/frame_NN/{filtered,visible}.npy`，形状 `(201,128,65)`，下标 $i$ 对应 $t=i/4$。仅截断场直接从 1024² 保留严格 $|k_x|,|k_y|<64$ 的系数，过滤场随后再乘 $\exp[-(4\pi/128)^2q/24]$。数组事先分配，未完成时以已发布的检查点为准，不能将未写区域当作零流场。若失败，只使用标明的 `valid_rows`。
- 每 20000 步原子发布同一临时目录的 `resume.npz`，恢复时检查版本、状态、历史、监测器和已完成的场摘要。续算覆盖检查点以后未确认的数据。正式文件和缓存校验完毕后移除该临时检查点，完整轨道跳过。进程中断后若有丢弃的步数，其成本不会进入已确认的区间。`gpu_s` 是同步 CUDA 事件区间总和，受其他 GPU 工作负载影响。`wall_s` 是相同区间墙钟，`total_wall_s` 包含读入、准备及诊断，不含结束时的压缩归档。

## 重现

使用 Linux、Python 3.12.3、CuPy 14.3.0、CUDA 运行时 12.9、cuFFT 11.4.1、NumPy 2.5.5、SciPy 1.18.1、h5py 3.16.0。验证设备为 NVIDIA RTX PRO 4500 Blackwell，Compute Capability 12.0。准备一个工作目录，包含 `dns/Case1-test.mat` 及 `env/` Python 环境。下列命令在本目录执行。归档审计不需 CUDA。重复运行会核验并跳过完整结果，若准备全新复算，请用独立副本和独立临时目录，保留原始签名。

```bash
export work=/path/to/work
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work/reference50"
export CUPY_CACHE_DIR="$work/reference50/cupy" CUDA_CACHE_PATH="$work/reference50/cuda"
export TMPDIR="$work/reference50"
taskset -c 4 nice -n 3 "$work/env/bin/python" -B -u run50.py --validate
taskset -c 4 nice -n 3 "$work/env/bin/python" -B -u run50.py --long --frames 0 9 19
```

`--validate` 还需[留出试验](../rollout/ARCHIVE.md)的六层本机过滤场缓存，脚本会校验其来源。必须核验的帧为第 0 帧。已签名验证通过的环境才能启动长程。正式计算也会核验现有的短窗场缓存，若其余起点缓存缺失则改核验已归档的谱值。`--frames` 可以只给一个起点。使用同一命令恢复。CPU 核号可换为本机允许的一个核号。

```bash
python -B audit.py --require-all
python -B audit.py --require-all --cache "$work"
python -B instability.py
python -B -m pytest -q -p no:cacheprovider test_reference.py test_ab2.py
python -B paired.py
```

第一行只需归档与 NumPy。第二行加核对本机场缓存。`paired.py` 使用[12 条原始 LES 轨道](../long_run/README.md)，校验[源记录](data/les_sources.json)与各自的谱 SHA-256 后计算同初值对照。在本次失败归档上，最后一行按预期只写出轨道状态表并抛出缺少完整队列的异常，不生成配对分数。重新尝试运行原 AB2 也不会覆盖已签名失败记录。重建进程成本时另用 `python -B activity.py "$work"` 读取 `$work/reference50/long.log`，日志的首尾由启动命令外的 shell 记录完整 UTC 时间。运行到第一个检查点后也可仅执行 `python -B checkpoints.py "$work" 0` 查看第 0 帧最新确认状态。
