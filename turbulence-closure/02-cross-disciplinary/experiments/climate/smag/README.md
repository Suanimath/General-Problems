# 静态 Smagorinsky 的谱移植

2026-12-26。取 van Gastelen、Edeling 与 Sanderse 的 [Computers & Fluids 311 (2026) 107028](https://doi.org/10.1016/j.compfluid.2026.107028) 中用于比较的静态 SMAG。**默认采用作者声明用于离散计算的式 (23)**，保留原文的网格间距和系数。这里给出单帧高斯输入与共用谱积分器上的对照。未重新选参。

## 1　原文的两个不同算子

[论文式 (21) 至 (23)](https://www.sciencedirect.com/science/article/pii/S0045793026000708)给出连续式 $c=\nabla\cdot(\nu_t S)$，并在离散式 (23) 把 $\nu_t$ 放到散度外。这里取通常的对称速度梯度 $S=(\nabla u+\nabla u^\top)/2$。在边长 $2\pi$ 的方形周期域上，令 $h=2\pi/N$，

$$
\nu_t=(C_s h)^2\sqrt{2\,\mathrm{tr}(S^2)},\qquad
c_{23}=\nu_t\,\nabla\cdot S .
$$

这两种写法相差 $S\nabla\nu_t$。式 (23) 未在 $S$ 前另乘 2。若引入这个因子，同一组 $C_s$ 会带来两倍的闭合强度。根据[第 5.1 节](https://ir.cwi.nl/pub/36288/36288.pdf#page=7)，作者比较了 0 至 0.30、步长 0.01 的系数，目标是训练场 $t=2$ 的分箱动能谱在对数空间的二范数误差。直接使用其公布结果。

| $N$ | 32 | 64 | 128 |
|---|---:|---:|---:|
| $C_s$ | 0.23 | 0.22 | 0.18 |

**源码的可验证范围。** [论文数据说明](https://ir.cwi.nl/pub/36288/36288.pdf#page=15)称生成训练数据的程序及神经网络实现可按请求索取。正文提及 Julia 与 Flux.jl。未取得能确证为该文静态 SMAG 算例的原始执行脚本或版本号。[先前审查](../BASELINES.md)列出的 [Julia 涡黏实现](https://github.com/agdestein/IncompressibleNavierStokes.jl/blob/b932054441a5c14709ae1407d71b2527200ab176/src/eddyviscosity.jl)和 [Kolmogorov 示例](https://github.com/agdestein/IncompressibleNavierStokes.jl/blob/b932054441a5c14709ae1407d71b2527200ab176/examples/Kolmogorov2D.jl)是相关公开项目，缺少它们就是本论文计算路径的证据。因而以正文式 (23) 为准，不能断言已和原作者软件逐位比对。

## 2　如何移植

原文使用交错有限体积网格和速度面平均。本地保持与 [Batch](../cuda/batch.py) 相同的 Fourier 方形带 $|k_i|<N/2$、去零模与 Nyquist、输入输出和时间推进。在已滤波的涡量 $w$ 上，$\psi_k=w_k/|k|^2$，$u=(\psi_y,-\psi_x)$。令 $A=\partial_xu_x,\ B=(\partial_yu_x+\partial_xu_y)/2$。不可压缩性给出

$$
S_{xx}=-S_{yy}=A,\quad S_{xy}=B,\quad
\nabla\cdot S=\tfrac12\nabla^2 u=\tfrac12(-\partial_y w,\partial_x w),\quad
\tfrac12\nu_t=(C_s h)^2\sqrt{A^2+B^2}.
$$

于是给涡量方程添加 $\mathrm{curl}\,c_{23}=\nabla\cdot(\nu_t\nabla w/2)$。将平流合并后，[CUDA 算子](operators.cu)计算

$$
F_i=-u_i w+\tfrac12\nu_t\partial_i w,\qquad
\widehat R_k=i k_x\widehat F_{x,k}+i k_y\widehat F_{y,k}.
$$

闭合对拟涡能 $\langle w^2\rangle/2$ 变化率的贡献为 $-\langle\nu_t|\nabla w|^2\rangle/2\le0$。这项检验能发现扩散符号错误，不能保证给定时间步的数值稳定性。原文有限体积位置插值、边界通量和实际频率响应未逐项复制。

- 在 $3N/2$ 的求积网格上，[频谱乘子](symbols.py)为每级生成 $u_x,u_y,A,B,w,\partial_xw,\partial_yw$，共 7 个实逆变换。两个通量共用一个批量正变换计划，计 2 个实正变换。五级总计 **45 个实变换**。cuFFT 两向均无归一化，正变换输出除以 $(3N/2)^2$。平流二次项能精确去混叠，平方根带来的非多项式项仍有求积误差。
- 高斯宽度 $d=\text{cells}\cdot h$ 决定初场和外力滤波，$g_k=\exp(-d^2|k|^2/24)$。$C_s h$ 使用 LES 网格间距，和 $d$、补零网格间距分开。`axis=1` 对应涡量强迫 $-4\cos(4y)$，`axis=0` 切至 $x$。五级 CN/RK4 每级更新显式涡黏项，隐式部分为分子黏性与线性拖曳。
- [Smag](smag.py)以 `from smag import Smag, work` 导入。`Smag(n, "smag", batch, k, interval=H, cells=2., nu=.001, axis=1, capture=True)` 支持 `rhs(x)`、`run(x, frames)`、`run(None, frames)` 与 `close()`。`work("smag", n)` 返回 45。`rhs(x)` 只给非线性项并重置续算状态。归档、失败标志、CUDA 事件和墙钟均复用主线约定。

## 3　校验与限制

[独立 SciPy 参考](reference.py)使用双边复谱和两分量速度，组装完整应变张量，先求散度再乘涡黏，按平流形式计算对流，作压力投影后积分。单个剪切波 $u_x=\sin(3y)/3$、$u_y=0$ 在 $32^2$ 的正三次模上，式 (23) 的涡量右端为 0.00187106，连续式 (21) 则为 0.00389629。两者均通过独立求积核对。连续式只用于区别算子。

[CPU 交叉校验](cpu_check.csv)把参考与 NumPy 涡量通量实现逐项比较。采用[验证轨道 0](../../kf256/validation/README.md)的第 250、32、0 帧分别作初值，比较三个初始右端，另从第 250 帧走 8 个 $H/190$ 步。四组参数覆盖 $32^2,64^2$、`cells=3`、改变强迫轴及黏性。初始右端最大相对差 $2.74\times10^{-15}$，八步内最大场相对差 $1.63\times10^{-15}$，归一化拟涡能收支残差至多 $1.60\times10^{-15}$。第三档系数另以合成波核验。未访问 KF256 测试集或真实预测缓存。

在本目录运行 [validate.py](validate.py)。开发时仅执行 CPU 路径，CUDA 源码做过主机 C++ 语法检查。GPU 空档运行第二组命令后才有 `validation.csv`。GPU 脚本还会检查分段与整段、图捕获与普通调用、失败成员隔离，未完成这些检查前不应把 CPU 数值差当成 GPU 验收成绩。

~~~bash
export work=/tmp/gp-cfd.0hloznch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" nice -n 15 "$work/env/bin/python" -B validate.py --cpu-only
~~~

~~~bash
export ctp="$work/env/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$ctp/cuda_runtime/lib:$ctp/cuda_nvrtc/lib:$ctp/nvjitlink/lib:$ctp/cufft/lib:$LD_LIBRARY_PATH"
CUDA_VISIBLE_DEVICES=0 nice -n 15 "$work/env/bin/python" -B validate.py
~~~
