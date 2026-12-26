# 动态 Leith 与 SDMM-2 的 FP64 移植

2026-12-26。给 [KF256 长时比较](../DESIGN.md)提供两个无需训练的单帧起步对照。实现使用主线常微分方程积分器、输入和计时。只用验证轨道 0 做了数值校验，未读训练或测试文件，未计正式成绩。

## 1　如何调用

从 `experiments/climate` 目录或将其加入 Python 路径后可直接导入。`x` 是与 [Batch](../cuda/batch.py) 相同的连续 NumPy `complex128` 数组，形状为 `(batch, n, n//2+1)`。输入为正向归一化的高斯滤波涡量实半谱，空间轴顺序为 $[y,x]$，零模和两条 Nyquist 线为零。两个模型名分别是 `dynamic` 与 `sdmm2`。

~~~python
from dynamic import Dynamic, H, work

engine = Dynamic(n, model, len(x), k, interval=H, cells=2., nu=.001, axis=1,
                 capture=True, scale_invariant=True)
try:
    nonlinear = engine.rhs(x)
    fields, obs, timing = engine.run(x, frames)
    more, obs, timing2 = engine.run(None, frames)
finally:
    engine.close()
~~~

- `rhs` 只返回当前非线性项。此操作会重置状态，随后用 `run(x, ...)` 开始新轨道。`k` 是每个输出间隔的完整时间步数，`interval` 默认约 0.999279。`fields` 包括起点，形状为 `(frames+1, *x.shape)`。续算时上一块末帧与下一块首帧相同。`timing` 内含 `wall_s` 与 `device_s`，沿用 [Batch.run](../cuda/batch.py)。
- `obs` 每成员 24 个数。索引 0 至 10 沿用主线，索引 4、5 分别为完成步计数和首次失败步，失败按主线归零且不可恢复。索引 17、18 为最后一级的 $b,a$，19、20 分别累计 $M,H$ 的零分母次数，21、22 分别累计 $b,a$ 为负的级数。DLeith 不求 $a$。两种模型都没有额外限幅或事后投影。
- `work(model,n)` 给出每成员每完整步的 $3N/2$ 实变换数。每个 RK 级的两种尺度共用一个批量逆变换计划和一个批量正变换计划，系数按每条轨道单独归约。实际预算使用实测耗时。

| 模型 | 每尺度每级逆变换 | 每尺度每级正变换 | 两尺度五级合计 |
|---|---:|---:|---:|
| `dynamic` | 4 | 3 | 70 |
| `sdmm2` | 14 | 4 | 180 |

## 2　公式、符号和尺度约定

按 [Suresh Babu、Sadam 与 Lermusiaux，式 (9)–(20)](https://arxiv.org/pdf/2607.27567#page=4)、[式 (31)](https://arxiv.org/pdf/2607.27567#page=8)和[第 VI 节与附录 A](https://arxiv.org/html/2607.27567)移植。令 $w$ 为当前已滤波涡量，$d=\text{cells}\,2\pi/N$。原文采用 $\nabla^2\psi=w,\ u=(-\psi_y,\psi_x)$。本地 GPU 用符号相反的流函数，速度相同。记 $J(w)=u\cdot\nabla w$ 为方程左侧的正号平流，定义

$$
F(w)=\nabla\cdot(|\nabla w|\nabla w),\qquad
P_d(w)=-\partial_i\left[
\frac{d^2}{12}\partial_j u_i\partial_j w+
\frac{d^4}{288}\partial_{jm}u_i\partial_{jm}w\right].
$$

`axis=1` 时涡量强迫为 $-4\cos(4y)$，`axis=0` 时改为 $-4\cos(4x)$。推进 $w$ 时对强迫乘 $g=\exp(-d^2|\boldsymbol k|^2/24)$。每一级重新算

$$
L=J(Tw)-TJ(w),\quad M=\rho F(Tw)-TF(w),\quad H=P_{2d}(Tw)-TP_d(w),
$$
$$
b=\frac{\langle LM\rangle}{\langle M^2\rangle},\qquad
a=\frac{\langle LH\rangle-b\langle MH\rangle}{\langle H^2\rangle},
\qquad R=-J(w)+bF(w)+aP_d(w).
$$

$R$ 是 `rhs` 的返回值。动态 Leith 只求 $b$ 并置 $a=0$。零分母对应的系数置零，非零值不加正则项。允许负值，与 2026 年论文第 VI 节一致。GPU 保存 $A=-J$，故代码取 $L=TA(w)-A(Tw)$。由周期分部积分，$\langle w,F\rangle=-\langle|\nabla w|^3\rangle$，可检查耗散方向。

**尺度比修正。** [早先的审查](../BASELINES.md)只列了 $\rho=1$。2026 年式 (11) 把 $b=(C_l d)^3$ 吸收入系数，式 (20) 使用了带滤波宽度参数的算子，但未把尺度比展开。继续核查同一团队的 [OCEANS 2025 论文](https://doi.org/10.23919/OCEANS59106.2025.11245082)发现，[第 4 页式 (14)](https://arxiv.org/pdf/2508.06678#page=4)明确在测试尺度项乘以宽度比的三次方。[py2d 的动态 Leith](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/eddy_viscosity_models.py#L237-L252)也分别乘各尺度宽度的三次方，其滤波、裁剪和局部黏性形式不同。由此采用以下可区分的约定。

- **默认 `scale_invariant=True`** 固定无量纲 $C_l$，故 $\rho=(2d/d)^3=8$。把 $P_d$ 换成 $P_{2d}$ 时也相应放大其二阶与四阶系数。应优先用这一版作为经典动态对照。
- `scale_invariant=False` 固定有量纲 $b$，即 $\rho=1$，保留作敏感性对照。两者的 FFT 和归约开销相同。验证轨道 0 第 250 帧的 $N=32,64$ 上，默认 $b$ 约为 $1.1233\times10^{-4},2.9571\times10^{-5}$，后一约定分别为 $-9.7328\times10^{-4},-2.9255\times10^{-4}$。尺度约定会改变方向，不能混报。

**滤波与截断。** 测试滤波器是
$T_k=\mathbf1_{|\boldsymbol k|\le N/2}\exp[-(2d)^2|\boldsymbol k|^2/24]$，它直接作用在已滤波的 $w$ 上。附录 A 式 (40) 给出径向截断和唯一的 $k_c=N_{\rm LES}/2$。本移植在同一 LES 网格上做测试滤波，未另设半尺寸网格。为保持输入、输出和其他方法一致，主线可见谱及两尺度的非线性输出仍为 $|k_i|<N/2$ 的方形带。原文用 2/3 去混叠，此处用 $3N/2$ 补零求积，对二次项可精确去混叠。$|\nabla w|\nabla w$ 含平方根，求积仍有离散误差。原文展示 $128^2,512^2$ 的其他工况。本工作没有作者的逐级数值轨迹可作逐位核对。

## 3　校验覆盖和结果

[CPU 参考](reference.py)使用 SciPy 的完整复数频谱、笛卡尔张量收缩和实空间域平均。它先拟合 $C_l^3$ 再还原 $b$。[GPU 版本](dynamic.py)使用 [主线谐波表](../cuda/batch.py)、[独立 CUDA 算子](operators.cu)和加权实半谱的 Parseval 内积，直接拟合 $b$。CPU 的解析双波检查单独验证平流与梯度展开的符号和因子，另检查 Leith 耗散恒等式、圆形截止边界以及零场。

[校验脚本](validate.py)仅从[验证轨道 0 的已下载前缀](../../kf256/validation/README.md)读第 250、32、0 帧，三者都作独立初值。在 $N=32,64$ 检查两种模型、两种系数约定，另检查 `cells=3` 和改变黏度、强迫轴。共 16 组，在三个初值上比较非线性右端与系数，在第 250 帧开始比较 8 个 $H/190$ 步的最终状态。这里 $H$ 表示代码中的存档时间间隔。通过重启、连续运行、CUDA Graph 开关和零场诱发的单成员失败隔离检查。

| [验证结果](validation.csv) | 16 组最大差异 |
|---|---:|
| 非线性项相对二范数 | $7.67\times10^{-16}$ |
| 八步后半谱相对二范数 | $1.154\times10^{-15}$ |
| $b$ 绝对误差 | $3.253\times10^{-19}$ |
| $a$ 绝对误差 | $6.661\times10^{-16}$ |

这些差异只反映两种实现的数值一致性。长时间精度、稳定性和同预算排名需另测。复查环境为 Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1、CuPy 14.3.0。在本目录设 `work` 为含虚拟环境与验证前缀的临时目录。

~~~bash
export work=/tmp/gp-cfd.0hloznch
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:$LD_LIBRARY_PATH"
nice -n 15 "$work/env/bin/python" -B validate.py
~~~
