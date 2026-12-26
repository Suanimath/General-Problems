# NGMR 的带记忆 GPU 对照

2026-12-26。以 [Ugliotti 等的 JFM 论文](https://doi.org/10.1017/jfm.2026.12342)和[固定提交中的批处理程序](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/Papers/Ugliotti_JFM_2026/Generate_Data/Batch_Runs/Batch_NGMR.py#L52-L90)为依据，优先采用批处理实际调用的 [`LES_w_TR`](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/subgrid_models.py#L2380-L2539) 的系数与显隐式分拆。用于 KF256 单帧起步的同预算对照。已校验本地 CPU 与 GPU 路径，未运行正式基准。

## 1　接口与内存

从 `experiments/climate` 目录导入。[NGMR](ngmr.py)复用 [Batch](../cuda/batch.py) 的检查、计时、存档、时间步失败判定与 CUDA Graph 调度。输入 `x` 为 C 连续、`complex128`、形状 `(batch,n,n//2+1)` 的高斯滤波涡量正向归一化实半谱，空间轴为 $[y,x]$，零模与两条 Nyquist 线为零。

~~~python
from ngmr import NGMR, H, work

solver = NGMR(n, "ngmr", len(x), k, interval=H, cells=2., nu=.001, axis=1)
try:
    nonlinear = solver.rhs(x)
    first, stats1, timing1 = solver.run(x, frames)
    second, stats2, timing2 = solver.run(None, frames)
finally:
    solver.close()
~~~

- 传入新 `x` 将两条应力谱和低存储 RK 的累加量清零。**分块续算用 `run(None, frames)`**。若把 `first[-1]` 再作为显式输入，隐藏应力会被重置。公开输入不接收 DNS 应力。输出包含首帧，形状 `(frames+1,batch,n,n//2+1)`。
- `rhs(x)` 用零初始应力测当前非线性涡量项，会终止旧的续算链。`memory()` 可在计时外取应力谱副本，形状 `(batch,2,n,n//2+1)`。`inspect()` 在已滚动状态返回两组显式右端和两个六阶系数，排除外力、黏性、拖曳及隐式六阶项，不中断续算。
- `stats` 即 24 列 `obs`，索引 4、5 为已完成步数与首次失败步。17、18 为末级入口估计的 $\eta_u,\eta_R$。每完整步除主线涡量判据外还检查应力非有限值。失败成员的三组谱持续归零。有限应力不裁剪。`timing` 沿用 `device_s` 与 `wall_s`，后者包含可见状态传输和诊断读回，双应力谱常驻显存。
- 每成员共持有一组涡量和两组应力。每级做 18 个 $3N/2$ 实逆变换，分别为速度 2、一阶导 3、二阶导 4、拉普拉斯梯度 3、应力 2、应力梯度 4。6 个实正变换对应动量通量 2、应力平流和衰减 2、应力产生项 2。用不可压缩关系消去冗余导数。每尺度每级各用一次批量逆变换和正变换。`work("ngmr", n)` 每完整步计 $5(18+6)=120$ 个变换。额外归约、内存流量和逐点运算都需在 GPU 实测时间中计入。

## 2　方程与离散细节

取 $d=\text{cells}\,2\pi/N$、$a=d^2/12$、$q=k_x^2+k_y^2$ 和 $G_\ell(k)=\exp(-\ell^2 q/24)$。从 $w$ 反演无散、零均值速度 $\boldsymbol u=(u,v)=(\psi_y,-\psi_x)$，$-\nabla^2\psi=w$。定义 $A_{ij}=\partial_j u_i$、$S=(A+A^\top)/2$。令

$$
R=\begin{pmatrix}r&s\\s&-r\end{pmatrix},\quad
I=\sqrt{4u_x^2+(u_y+v_x)^2+(u_y-v_x)^2},\qquad
\kappa=\frac{a^3}{4}\Vert\nabla\nabla^2\boldsymbol u\Vert_F^2.
$$

[作者的梯度项](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/subgrid_models.py#L2423-L2452)和应力一起作用在动量上。定义

$$
\tau_{ij}=a\,\partial_l u_i\partial_l u_j+
\frac{a^2}{2}\partial_{lm}u_i\partial_{lm}u_j+R_{ij},\qquad
T_{ij}=u_i u_j+\tau_{ij}.
$$

[CUDA 路径](operators.cu)直接取负散度的旋度。涡量显式非线性为
$(k_x^2-k_y^2)\widehat T_{xy}-2k_xk_y(\widehat T_{xx}-\widehat T_{yy})/2$。这会消去压力与应力的迹。加上 $G_d\widehat f$，其中 `axis=1` 用 $f=-4\cos(4y)$，`axis=0` 用 $-4\cos(4x)$。

[作者的无迹应力演化](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/subgrid_models.py#L2455-L2494)给出以下显式右端

$$
F_R=-\boldsymbol u\cdot\nabla\binom r s-0.15\,I\binom r s+
 G_{1.5d}\left[\binom{-ws}{wr}+\kappa\binom{u_x}{(u_y+v_x)/2}\right].
$$

这里的 $G_{1.5d}$ 作用于整个方括号，使用[作者的高斯核](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/utils.py#L362-L377)。$r,s$ 的空间均值允许非零。每级由当前输入场求空间平均

$$
\eta_u=\frac{a^3}{4d}\langle(2r^2+2s^2)^{1/4}\rangle,\qquad
\eta_R=a^3\langle I\rangle,\qquad
L_w=-(\nu q+0.1+\eta_u q^3),\quad L_R=-(\nu q+\eta_R q^3).
$$

应力方程不含背景拖曳。两种六阶项均用[代码的隐式处理](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/subgrid_models.py#L2495-L2539)。与[作者五级 CN/RK4](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/time_stepping.py#L163-L198)一致，显式求值先于隐式项。对每组场 $z$ 先算 $h\leftarrow F(z)+\beta_i h$，再用同一级的 $L$ 计算

$$
\mu=\tfrac12\delta t(\alpha_{i+1}-\alpha_i),\qquad
z\leftarrow\frac{(1+\mu L)z+\gamma_i\delta t\,h}{1-\mu L}.
$$

## 3　哪些细节有别于论文或原脚本

| 项目 | 本地采用的约定与依据 |
|---|---|
| 应力初始化 | [原批处理](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/Papers/Ugliotti_JFM_2026/Generate_Data/Batch_Runs/Batch_NGMR.py#L181-L195)从全分辨率场计算应力。这里采用[附录 E 的零初始化](https://arxiv.org/html/2602.15743v2#A5)，只读单帧粗场。附录测试的是 F5 的平稳统计，无法保证 KF256 的短期误差不受影响。 |
| 产生项和阻尼 | [论文式 (3.12)–(3.15)](https://arxiv.org/pdf/2602.15743v2#page=12)的 $\kappa=d^6\Vert\nabla\nabla^2\boldsymbol u\Vert_F^2/6912$ 与代码相同。论文写 $\alpha=1/4$，代码用 $0.15$，且额外平滑旋转项和 $\kappa S$。[文中对不变量的定义和随后等式](https://arxiv.org/html/2602.15743v2)存在因子差异，按代码用 $I^2=2S:S+2\Omega:\Omega=2A:A$，其中 $\Omega=(A-A^\top)/2$。 |
| 六阶系数 | 论文式 (3.13) 的动量局部系数前因子是 $d^5/20736$，代码的空间平均系数前因子为 $d^5/6912$。应力系数也在乘六阶导数前作空间平均。 |
| 截断与求积 | 作者用[半径 $N/3$ 的圆形掩码](https://github.com/cdggt/jax-cfd-sgs/blob/4154804c00753bd54f6b86d3a166f2d4a8435fda/jax_cfd/spectral/utils.py#L131-L159)，并在裁剪前先合成部分实场。本地所有状态采用主线 $|k_i|<N/2$ 方形带，实空间评价和系数归约在 $3N/2$ 格点上进行。二次项可精确去混叠，三次 $\kappa S$ 与非多项式模长仍有求积误差。 |
| 任务与步长 | 作者脚本为棋盘强迫、$d=6\pi/N$，依全场速度估计 CFL。本地使用 KF256 的正弦速度强迫、默认 $d=4\pi/N$，用给定 `interval/k` 决定步长。 |

## 4　独立数值检查

[CPU 参考](reference.py)用 SciPy 全复谱演化两分量速度，显式投影压力，按平流形式求非线性，构造完整应力矩阵并去迹，分开滤波两项产生项。它和 GPU 路径共享上述物理假设与带宽，未共享右端实现。解析校验覆盖单个剪切波的三次谐波、应力对涡量的反馈、常应力与零场。

[验证脚本](validate.py)仅用[验证轨道 0 的本地前缀](../../kf256/validation/README.md)，在第 250、32、0 帧分别核对初始右端，在第 250 帧起步核对 4 和 8 个 `H/190` 步后的耦合状态。包括 $N=32,64$，另测一次 `cells=3`、一次 `axis=0` 与 $\nu=5\times10^{-5}$。四组的[相对差异表](validation.csv)中，最大涡量场差为 $9.55\times10^{-16}$，应力场差为 $1.45\times10^{-15}$，应力均值差为 $9.17\times10^{-16}$。显式右端最大差为 $1.77\times10^{-14}$。

整段和两段运行的涡量、两个应力及 `obs` 逐位相同，关闭 CUDA Graph 后仍相同。若在第 4 步只保留涡量并清零应力，第 8 步涡量的相对变化在 $6.61\times10^{-5}$ 至 $2.07\times10^{-4}$。另验证了单个成员失败后其它成员的结果不变。以上仅证明两条本地实现一致，未与原作者的 JAX 轨迹逐位比对，也没有据此推断长期稳定性或同预算排名。

在本目录复查。使用已有环境，未安装额外依赖。

~~~bash
export work=/tmp/gp-cfd.0hloznch
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:$LD_LIBRARY_PATH"
nice -n 15 "$work/env/bin/python" -B validate.py
~~~
