# KF256 存档时间与方程核查

2026-12-26。独立核验限定于 [Yi He 的 KF256 发布版](https://doi.org/10.5281/zenodo.14801580)的 `v_vort_validate.npy` 第 0 条轨道。只对照方程与已归档的未来场，未读取训练集和测试集，也未使用或校准任何候选闭合。

**建议用 $\Delta T=0.9992789132512176$ 做相邻存档的物理时间间隔。** 这是按下述 JAX-CFD 约定从验证轨道反推的结果。档案所列 $0.00175$ 很接近积分器的内部步长。把它当成两帧间距，会显著缩短预测时长。

## 1　哪些信息来自原文

- [He 等，ICML 2025，第 16 页式 (15) 及数据说明](https://raw.githubusercontent.com/mlresearch/v267/main/assets/he25s/he25s.pdf#page=16)写明周期方域 $[0,2\pi]^2$、$256^2$ 网格、$\nu=10^{-3}$、$k=4$、速度每方向 7 和约 $1.7\times10^{-3}$ 的时间分辨率。式 (15) 未单列线性拖曳。相邻一段称每条轨道 500 帧共 10 秒，按 500 个采样段计约为 $0.02$ 每帧，按首尾 499 段计则约为 $0.02004$。
- [Zenodo 的数据说明](https://zenodo.org/records/14801580)称固定步幅 $0.00175$ 秒。[作者公开代码的固定版本](https://github.com/Hy23333/ChaosMeetsAttention/tree/83983ca3ef85202f3ab6dce713ac6d0b18dce390)包含论文说明、答辩材料与通道流脚本。这个版本没有可直接确定 KF256 保存间隔的生成脚本。
- 论文指向 [Dresdner 等](https://arxiv.org/abs/2207.00556)的 JAX-CFD 谱求解器。以数据发布时已有的 [JAX-CFD 演示程序](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/notebooks/spectral_forced_turbulence.ipynb)为起点。它的强迫算例采用 `max_velocity=7`、Courant 数 $0.5$、五阶段 CN/RK4，显式区分内部时间步与保存帧。按[步长函数](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/base/advection.py#L398-L416)，得 $\delta t=(2\pi/256)(0.5/7)=0.001753120900440733$。演示程序本身的输出频率不同，570 是下面的实测步数。

## 2　可复查的数值约定

在文件最后两维采用 $[x,y]$，取 $x_i=2\pi i/256$、$y_j=2\pi j/256$。若现有程序第一维表示 $y$，读入时只需转置。物理涡量的符号不变。所核对的方程为

$$
\partial_t\omega=-u\cdot\nabla\omega+10^{-3}\Delta\omega-0.1\omega-4\cos(4y),
\qquad u=(\partial_y\psi,-\partial_x\psi),\quad-\Delta\psi=\omega-\langle\omega\rangle .
$$

[强迫流入口](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/equations.py#L130-L220)给出拖曳 $0.1$、波数 4 与零格点偏移。[速度外力](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/base/forcings.py#L63-L97)为 $(\sin(4y),0)$，取旋度即得负余弦。归一化实 Fourier 谱在 $(0,4)$ 的外力系数为 $-2$。速度按[谱反演](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/utils.py#L154-L188)恢复，平均速度为零。$\nu$ 和拖曳是由文献、代码选定并联合验证的参数。没有单独从轨道拟合这些参数，故不声称它们在更一般的未知外力族里可唯一辨识。

[去混叠掩码](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/utils.py#L128-L135)作用于非线性项。对 $256\times129$ 的 `rfft2` 仅保留 $-85\le k_x\le84$、$0\le k_y\le85$。该方形截断在 $k_x$ 两边差一列。实场往返变换会将 $k_y=0$ 的正负 $k_x$ 配对，因此[频谱表](support.csv)在检验 $\pm85$ 差异时只统计 $k_y>0$。表中边界与带外数值均为相应模的范数除以总场范数，已计入半谱重数。

## 3　如何从存档帧核验时间

先在第 32 帧重新构造涡量谱，完全不向积分器提供下一帧。每步只在 $256^2$ 周期格点上计算 $-u\cdot\nabla\omega$ 后按上述掩码裁剪。将外力并入显式项 $F$，用 $L_k=-0.001|k|^2-0.1$ 处理隐式项。按[五阶段 CN/RK4 的系数和递推](https://github.com/google/jax-cfd/blob/0ec4a4c3c000b853485fcdf7f13de05f6f53b788/jax_cfd/spectral/time_stepping.py#L117-L196)，每个内部步令 $h=0$ 后依次算

$$
h\leftarrow F(w)+\beta_i h,\qquad r_i=\tfrac12\delta t(\alpha_{i+1}-\alpha_i),\qquad
w\leftarrow\frac{(1+r_i L)w+\gamma_i\delta t\,h}{1-r_iL}.
$$

[独立实现](check_kf.py)用 NumPy 和 SciPy 双精度运算。以 $\|\omega_\text{预报}-\omega_\text{存档}\|_2/\|\omega_\text{存档}\|_2$ 计误差。[第 32 → 33 帧的扫描表](stride_scan.csv)逐一列出 1 到 571 个内部步，最小误差出现在 570 步。固定这个结果后，在同一条轨道的起点、中段和末尾重启，独立看下一帧。每一对都从给定实场出发，没有从上一对继承额外状态。

[复算表](rollout.csv)的 `rel_zenodo` 使用一次 $0.00175$，`rel_paper_10s` 用 12 个等步长推进到 $0.02$。`rel_569` 等列按给定内部步数推进。`fitted_elapsed` 使用 569、571 步结果的中心斜率 $d$，将残差沿时间作一次线性投影，得到 $570\delta t+\langle\omega_\text{存档}-\omega_{570},d\rangle/\langle d,d\rangle$。这项只用于核查，未反馈给预测器。

| 初帧 | 按 $0.00175$ | 按 $0.02$ | 569 步 | 570 步 | 571 步 | 残差投影时间 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1.11185 | 1.10603 | 0.007259 | 0.0001401 | 0.007138 | 0.999293 |
| 0 | 1.65336 | 1.64495 | 0.030346 | 0.0004328 | 0.030150 | 0.999284 |
| 200 | 1.08780 | 1.08252 | 0.005681 | 0.0000838 | 0.005746 | 0.999269 |
| 498 | 1.02736 | 1.02244 | 0.006347 | 0.0001199 | 0.006294 | 0.999286 |

四次复算的 570 步输出与存档的空间相关系数均大于 0.9999999。第 32 帧只将掩码改为 $|k_x|\le85$、$0\le k_y\le85$，误差升至 0.003840，约为原来的 27 倍。[频谱表](support.csv)还显示，在抽查的 11 帧中，$k_y>0$ 时 $k_x=+85$ 列相对范数低于 $8\times10^{-9}$，而 $k_x=-85$ 列在 $9.3\times10^{-4}$ 至 $9.1\times10^{-3}$ 之间。方形以外相对范数小于 $3\times10^{-7}$，半径 85 的圆外则有 $0.0057$ 到 $0.0432$。这两项独立证据都支持原代码的非对称方形截断。

[差分检查](diagnostics.py)在 7 个时刻计算二阶、四阶中心差分，暂取档案间距为 1，再用瞬时方程右端对差分做最小二乘拟合。[14 个方向余弦](differences.csv)只有 0.015 至 0.152，残差占差分范数的 98.8% 以上。这里存档较稀，直接对相邻帧做差不能可靠辨识瞬时动力学或时间间隔。第 0 帧动能约 4.05，第 32 帧约 0.97，长期统计还需预先约定如何处理初始过渡。

**结论。** 可以按上述公开方程、步长与实测存档间隔直接向前推进。若间隔固定，首尾 499 段共约 498.64 个模型时间单位。复算误差仍高于舍入量级，不能据此确认原始内部精度、保存前的谱状态或生成程序的唯一性。抽查限定于验证轨道 0 的四个单间隔，未验证其它轨道或长期自由滚动的误差。

## 4　数据边界与复查命令

[Zenodo 原始记录](https://zenodo.org/records/14801580)由 Yi He 发布，授权为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录只提供核查程序和本次计算的统计量。`.npy` 头显示小端 float32、C 连续存储、形状 $40\times500\times256\times256$。这只说明存档精度，无法据此断言原求解器每个算子的运算精度。以帧号从零计，[下载脚本](fetch_first.py)只请求文件前缀 $[0,131072128)$，包括 128 字节文件头与 500 个场。每块均检查 HTTP 206 和精确的 Content-Range。该前缀的本地 SHA-256 为 `a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3`，没有核对需要读取其余轨道的整文件校验值。

在本目录中，使用已安装 NumPy 与 SciPy 的 Python。核查时版本为 Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1。下例使用单线程、降低进程优先级，临时目录置于代码库之外。

~~~bash
scratch=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=33554432
nice -n 15 python3 fetch_first.py "$scratch"
nice -n 15 python3 check_kf.py "$scratch"
nice -n 15 python3 diagnostics.py "$scratch"
~~~
