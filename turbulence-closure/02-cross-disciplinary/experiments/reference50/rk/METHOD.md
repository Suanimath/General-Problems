# 长参考 RK4 实现与归档

[实验记录](README.md) · [开始前的修订方案](PLAN.md) · [原 AB2 定义](../METHOD.md) · [稳定域检查](STABILITY.md) · [配对原方案](../PAIRED_PLAN.md)

本地提交 `fd8422d` 固定了 RK4 计算程序、两种步长的短窗核验、第 0 帧到 $T=12$ 的试运行及旧版两条失败记录。

## 同一空间方程和不同的时间格式

初值来自 [公开数据](https://doi.org/10.5281/zenodo.17173020) 中的 `Case1-test.mat`，完整文件 SHA-256 为 `fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe`。在 $[0,2\pi]^2$ 双周期域记 $q=|k|^2$，$\widehat\psi_k=\widehat\omega_k/q$，零模为零。保留 $|k_x|,|k_y|<512$。连续空间谱系数约定除以原网格点数 $1024^2$，在内存中取实 FFT 半谱，轴为 $[k_y,k_x]$。用 $1536^2$ 严格补零计算二次乘积并投影至保留频带。实际积分方程为

$$
A(w)=\mathcal P(\psi_x\omega_y-\psi_y\omega_x),\qquad
F(w)=A(w)-(0.1+q/20000)w+f,\qquad f(x)=-4\cos(4x),
$$

其中 $w=\widehat\omega$，$\mathcal P$ 包含变换回频域。计算时强迫给 $k_x=4,k_y=0$ 的存储系数加 $-2$，其共轭由实变换隐含。

每个完整时间步按 $y_1=w_n$，$y_2=w_n+\tfrac h2F(y_1)$，$y_3=w_n+\tfrac h2F(y_2)$，$y_4=w_n+hF(y_3)$ 计算。对四级向量 $z$ 记 $\langle z\rangle_b=(z_1+2z_2+2z_3+z_4)/6$。则 $w_{n+1}=w_n+h\langle F(y)\rangle_b$。每级重新计算平流、阻力、黏性和强迫。主步长 $h=0.0005$，细步长 $0.00025$ 仅用于短窗校验。

[GPU 驱动](gpu.py)复用[原 cuFFT 计划](../engine.py)和[两个核函数](../dns.cu) `lift`、`product`。每次右端含四个逆变换和一个正变换，前者合成一次批处理。其余由[新核函数](rk.cu)完成。全程复双精度，核编译关闭乘加融合。两个 CUDA Graph 均含 4 个完整 RK4 步，一份只推进，一份在最后一步额外记录收支所需的四个数组。每次输出前顺序提交整批图，GPU 维护右端次数、首次非有限或谱模超过 $10^4$ 的级号和历史峰值。每个触发步都按完整 RK4 步号 `attempted` 和 1–4 级号 `first_failed_stage` 记录。因批量异步执行，实际已发出的 `executed` 可能更大。采样时检查过滤动能或拟涡能是否超过初值 100 倍。原生外带拟涡能占比、相邻输出比和冻结系数稳定指标只作告警，阈值见[方案](PLAN.md)。过程中没有重滤、补步或更改系数。

## 采样和收支核验

每 500 步输出一次，共同时间间隔 $0.25$。短窗单独每 $0.05$ 输出一次。令 $W$ 是从原生谱只保留 $|k_x|,|k_y|<64$ 的半谱，过滤场为 $G_k W_k$，$G_k=\exp[-(4\pi/128)^2 q/24]$。按完整共轭计数，最近整数壳 $j$ 的拟涡能为 $Z_j=\tfrac12\sum_{k\in j}|w_k|^2$，动能在求和前再除以 $q$。全局诊断包括方截角部，比较指标单取第 1–64 壳。高壳占比从第 33 壳起，原生 `outer_Z_fraction` 则取 $\max(|k_x|,|k_y|)\ge384$。

保存每个输出区间的最后一步的 $w_n,\langle y\rangle_b,\langle A(y)\rangle_b,A(w_n)$，传到主机后只在内存中用于收支计算。令 $m=(w_{n+1}+w_n)/2$，$r=(w_{n+1}-w_n)/h$，则

$$
\varepsilon=r-\langle A(y)\rangle_b-f+(0.1+q/20000)\langle y\rangle_b.
$$

以实 Parseval 内积分别与 $m/q,m$ 配对，得到动能、拟涡能瞬时变化率的精确离散分解。`E_defect`、`Z_defect` 为对应残差，`max_abs_rhs_defect` 为 $\max_k|\varepsilon_k|$。`E_resolved`、`Z_resolved` 另以步前状态与第一阶段平流项配对，检查理想无黏性守恒项。`E_nl_step`、`Z_nl_step` 则含时间离散贡献，通常不为零。低残差说明实现与离散方程相符，不能据此断言解准确。

## 独立校验

- 每条短路径开始前用仅含受迫模的场核对线性解析递推。对两种步长下的第 0 帧，在第一个非零输出后额外执行一张图，关闭图及计划，从磁盘恢复并重建。比较 4 步后的原生状态、收支所需数组和计数器，均要求逐位一致。重复的四步单独计时。
- [独立非线性测试](nonlinear_test.py)取 $k=(4a,400b)$ 的封闭子格，$-127\le a\le127$，$b=-1,0,1$，共 765 个含零模的候选位置。强迫属于子格，任意二次和仍在子格或落出保留带。初值既有强迫模，也有 $(508,400)$ 等高频。按 $\sum_{p+q=k}(p_yq_x-p_xq_y)w_p w_q/|p|^2$ 沿 $x$ 用有限非周期卷积显式求和，保留正、负频率，不做 FFT。测试只取四步，把各级状态的加权平均、步前和步后场、非线性量与 GPU 结果逐项核对。无关观测数据，CPU 卷积仅用于单元测试。
- [六时刻比较](compare.py)核对原始输入、归一化半谱、三帧 [2000 步 AB2](../../rollout/README.md)及 [4000 步 AB2](../../refine/README.md) 的投影数组和每条 RK4 状态。速度、涡量按全方形截断归一，谱分量只取 1–64 壳。每一对的分母为 `denominator` 指示的参考。窗口内先用权 $(1,2,2,2,2,1)/10$ 取平均谱再求误差。
- [独立审计](inspect_records.py)不加载 GPU 或求解器。它重算来源、时间对齐、全壳积分、收支、首尾时间和警告条件。加 `--cache` 时逐层校验哈希，转换到实空间后再作完整复 FFT，显式计数共轭模态重建粗谱。原生终态也重建全谱、外带占比和速度峰值。
- [补充稳定性检查](STABILITY.md)从已采样原生谱计算空间速度插值上界，检查 RK4 全部频率对应的冻结线性稳定域。已采样时刻之间的快速变化未受此界控制。

## 临时缓存和可恢复计时

`data/{name}.json` 记录配置、硬件和程序签名、输入、逐步采样摘要及成本，`.npz` 保存 `spectra`、`visible_spectra`、`native_spectra`，依次为过滤、仅方截、原生的动能和拟涡能谱，形状依次为 $(T,2,92),(T,2,92),(T,2,725)$。这里 $T$ 指实际保存的输出层数。`.complete.json` 是原子发布的文件签名单，失败时也会发布并注明 `status`。`check-NN-main` 和 `check-NN-half` 表示两个短窗步长，`probe-00` 从第 0 帧主步长第 500 步延续至 24000 步，`NN-dns` 为正式长参考。各名称对应各自的 `$work/reference50/rk/{name}/` 子目录。

临时目录中的 `filtered.npy` 和 `visible.npy` 以小端 complex128、时间在前的 C 顺序半谱存储，每层 $(128,65)$。临时 `final.npz` 保留最后一次原生状态和监测器。长计算每 5000 步原子发布 `resume.npz`，另含已确认的签名、谱、场摘要和成本。中断后用同一命令恢复，先核对签名再从该状态继续。预分配缓存只认检查点确定的前缀和正式归档的 `valid_rows`。短窗与长轨道分目录保留，重用前缀要校验输入、积分器、所有谱及缓存签名。复用时只拿每第 5 个短窗输出，使长轨道间隔仍为 0.25。

`gpu_s` 是 CUDA 同步事件之间的设备流时间之和，受共用 GPU 的其他作业影响。`wall_s` 为相同推进区段的主机时间，`total_wall_s` 含准备、诊断和检查点，终端压缩写盘除外。首个主步长短窗已包含在线路成本中，`episodes` 列出活动区段，`reused_gpu_s` 是父记录复用部分。计算整个项目花费时每个前缀只能加一次。临时中断且尚未确认的增量不进入恢复后的历史。设备计时不等于独占 GPU 等效算力，不能直接据此比较闭合模型效率。


## 复现

推荐 Linux、Python 3.12、CuPy 14.3、CUDA runtime 12.9、cuFFT 11.4.1。具体版本和全部积分源哈希见任一 `data/check-*.json`。全新积分需要单独工作副本，保留原已签名记录。对新副本应使用空的 `rk/data` 输出目录、独立 `$work`、已签名的 [AB2 主线文件和六层缓存](../../rollout/ARCHIVE.md)以及[半步长原生参考缓存](../../refine/README.md)。后者为 `frame_NN_4000.npz`。短窗实际运行时设备为 NVIDIA RTX PRO 4500 Blackwell。主机核号可按机器调整，所有命令从本目录执行。

已归档结果可直接核验，第一、二行只需 NumPy，第三行另需 pytest。完成三条正式轨道后可在第一行加 `--require-all`，持有本机临时场时可再加 `--cache "$work"`。

```bash
python -B inspect_records.py
python -B stability.py
python -B -m pytest -q -p no:cacheprovider test_rk.py
python -B sensitivity.py
```

独立复算时，`$work` 下准备 `env/` 与 `dns/Case1-test.mat`。与被验证版本相同的运行时和源码才可沿用现有检查点。先执行短窗核验和稳定性试运行。

```bash
export work=/path/to/work
export refine=/path/to/refine-cache
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work/reference50/rk"
export CUPY_CACHE_DIR="$work/reference50/cupy" CUDA_CACHE_PATH="$work/reference50/cuda"
export TMPDIR="$work/reference50"
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u check.py --refine "$refine"
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u compare.py --refine "$refine"
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u long.py --probe
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u nonlinear_test.py
"$work/env/bin/python" -B inspect_records.py --cache "$work"
```

三个正式起点使用共同配置，先完成的独立前缀由程序核对后接续。正式排程与短程验证分开。下面前两行依次为启动长程、查看最近确认检查点。最后一行要求所有同初值轨道均完整。

```bash
taskset -c 6 nice -n 3 "$work/env/bin/python" -B -u long.py --long --frames 0 9 19
"$work/env/bin/python" -B checkpoint.py "$work" 00-dns
"$work/env/bin/python" -B inspect_records.py --require-all --cache "$work"
"$work/env/bin/python" -B stability.py --require-all
"$work/env/bin/python" -B long_scores.py
```


## 复算费用、配对与作图

`cost.py` 对 `episodes` 做去重，核验首尾与复用份额后写出 [cost.json](data/cost.json)。主步长求解、半步长校验和额外单元测试分列，图捕获、预热及关机不计入已明确计数的右端。若原 AB2 进程日志已归档，另报告各 RK4 轨道活动区段与原 AB2 进程的墙钟交集，不把这一交集再从任一设备事件时间扣除。

`long_scores.py` 复用原始 12 条 E1 预测并核验相同初值。`independent.py` 读取原始 15 份诊断和分壳档案，另按高精度逐段求和验证配对全部表格，使用 NumPy 加 Python 标准库即可。`figures.py` 需要 Matplotlib，系统有 Noto Sans CJK SC 等中文字体时优先使用中文。程序从 `$work` 加载数据的时段只有数值运行和加 `--cache` 的额外检查。以下操作针对已完整保存的正式轨道。

```bash
python -B cost.py --require-all
python -B long_scores.py
python -B independent.py
python -B figures.py --long
python -B -m pytest -q -p no:cacheprovider test_rk.py
```
