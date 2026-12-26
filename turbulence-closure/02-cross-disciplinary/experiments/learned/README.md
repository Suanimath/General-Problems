# 公开 JAX-CFD 学习插值对照

本目录只做 CPU 合成场单步复核。没有用 KF256 初值、未来帧或任何实验预测，也没有用 GPU。沿用 [Kochkov 等的 LI](https://doi.org/10.1073/pnas.2101784118)，不训练或标定。原文的高分辨率参考、硬件和误差指标与[本地复验](../reserve/SPLIT.md)不同。

## 权重、依赖与原始算子

[官方推理 notebook](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/notebooks/ml_model_inference_demo.ipynb) 指定 [jax-cfd 0.1.0](https://pypi.org/project/jax-cfd/0.1.0/) 和 [Google LI 模型](https://storage.googleapis.com/gresearch/jax-cfd/public_models/LI_ckpt.pkl?generation=1635548258119866)。固定对象长 1,023,279 字节，SHA-256 为 `eb65937929691a35f9394de91eeb7969bd1f9e8f05f1d43f50942d6a9f376c6c`。训练步标记为 500000。

- [读取器](checkpoint.py) 对非指定对象直接拒绝。使用 `pickletools.genops` 静态检查协议、字段、顺序、字节边界、步长、配置和训练步。只在固定位置按小端 IEEE float32 读取 [14 个有限张量](tensors.json)，共 255096 个数。不调用 unpickler、对象构造或文件中的函数。Gin 只解释本目录源码中的常量，且逐字符与对象的惰性字符串比对。张量在编译前一次性上设备。
- [准备程序](prepare.py) 校验 PyPI wheel 摘要，复制到临时目录。对 JAX 改名的树操作、数组类型、设备计数和优化器导入做替换，去掉 Haiku 不再支持的 profiler 命名包装。保留方程、卷积、层名和参数。依赖及模型均在版本库外。程序独占本进程的 Gin 配置，每种精度请另起进程。
- **必须留意版本。** [新版源码](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/jax_cfd/ml/advections.py#L73-L95) 的 `self_advection` 使用 `@gin.register`。从[默认参数](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/jax_cfd/ml/equations.py#L91-L103) 直接调用时，旧配置没有绑定学习平流，编译后卷积数为零。正式入口只接受 0.1.0。[复核程序](validate.py) 对较新的固定提交另行显式绑定 `modular_navier_stokes_model.convection_module = @self_advection`，核查重新出现的七个卷积及单步相符性。

沿用 [Kolmogorov 配置](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/jax_cfd/ml/physics_configs/kolmogorov_forcing.gin)。周期域 $[0,2\pi)^2$，密度 1，$\nu=10^{-3}$，速度源 $(\sin 4y,0)-0.1\boldsymbol u$，源项在面中心采样。每个原生步将两速度分量乘 0.2，经过六层 64 通道周期 $3\times3$ 卷积与 ReLU，末层 120 通道。八组 15 个数各生成一组和为一的 $4\times4$ 插值系数，分别插值输运速度和被输运分量。显式一阶通量散度与源项更新后做离散压力投影，再用后向 Euler 隐式黏性扩散。没有额外谱滤波、裁剪或涡黏性。

原 notebook 默认选择 `kolmogorov_re_1000`，还从其演示用 NetCDF 读物理配置。本次没有读取演示数据，按权重中给出的同一组物理参数和公开配置核查。

## 单帧适配与输出

[接口](li.py) 使用 $N=64,\ h=2\pi/N$。粗输入 `coarse` 是 `[B,64,33]`，使用[现有约定](../kf256/run_kf.py)的实场 $[y,x]$、正向归一化 rFFT 半谱，去零模和两条 Nyquist。令 $r^2=k^2+l^2$，$(k,l)=(k_x,k_y)$，$G=\exp(-sr^2)$，$s=(4\pi/N)^2/24$。可见带上用 $W=\bar\omega/G$，无带外补全。取 $\operatorname{sinc}(a)=\sin(\pi a)/(\pi a)$，零点补 1。对周期三角插值的流函数在面上积分，得到
$$
A_u=e^{ih(k+l/2)}\operatorname{sinc}(l/N),\quad
A_v=e^{ih(k/2+l)}\operatorname{sinc}(k/N),\qquad
\widehat U=A_u\,ilW/r^2,\quad \widehat V=-A_v\,ikW/r^2.
$$
逆变换后转置为 `[B,2,x,y]`，两面偏移分别为 $(1,1/2),(1/2,1)$。相邻面通量来自相同角点的流函数差，离散散度为零。每次观测按
$$
\widehat{\bar\omega}=G(ik\widehat V/A_v-il\widehat U/A_u)
$$
重回相同可见带。滤波只影响输入输出。回传到下一块的仍是完整交错速度。

`faces` 直接接受粗交错速度。另设 `native_faces` 接受 `[B,2,256,256]` 细面速度，调用作者的 `resize.downsample_staggered_velocity`，法向取每四个面中最后一个，切向平均四段。`native` 接受 `[B,256,256]` 细网格实涡量，物理轴 $[x,y]$，先用上述面公式在 256 上构造面速度，再走原生降采样。由谱涡量构造面值是本地适配。**两个细输入入口均可混入带外初值信息，只能另列。** 合成试验增加 $k_x=47$ 的单模后，原生降采样的面速度发生可测变化。

## 时间、失效与成本

权重内的 float64 步长常量 $\delta t=0.007012483601762931$。与[验证轨道确定的存档距](../kf256/validation/README.md) 恰有 $H=142.5\delta t$。所有积分步等长。偶数档取整步，奇数档只对两侧整步的面速度观察值取平均，不改积分状态。第 499 档用第 71107、71108 步，须付满 71108 步的成本。累计输出不含初帧。FP32 使用原权重和单精度求解。FP64 是把同一组数精确升格后的附加口径，不能恢复训练时已损失的精度。

`monitor=True` 对每条轨道、每次实际推进后的整步计算 $M=\operatorname{mean}(U^2+V^2)$。非有限或 $M>10^8$ 时记录首次整步号，将失败成员置零并继续占批位。跨块保留 `first_bad`、`peak_speed2` 和标量 `steps`、`frames`。前者从 1 计，0 表示无失败。峰值含触发步，非有限记为 $+\infty$。失败所在档观察值清零。外部计分必须结合失效记录，另查每档的公共能量与拟涡能条件。这个面值监测本身并不等价于逐步的谱峰监测。

对任一非零保留模，归一化 Parseval 等式与实场共轭伙伴给出 $\|(\widehat U,\widehat V)\|_2\le\sqrt{M/2}$。由 $1/|A_j|\le\pi/2$ 及 Cauchy 不等式，
$$
|\widehat{\bar\omega}|\le {\pi r e^{-sr^2}\over2\sqrt 2}\sqrt M
\le {\pi\over4\sqrt{se}}\sqrt M <12\sqrt M.
$$
因此当各整步 $M$ 明显低于 $(10^4/12)^2$，可在数学上排除保留模超过 $10^4$。奇数档凸组合也满足相同上界。未加 $G$ 的版本可用 $31\pi/2<49$。这是精确算术的充分条件，接近边界或越过充分条件时需另查真实峰值，不能直接判失败。

CPU 编译后每个原生步有 7 次卷积和 6 次二维实变换（投影一正一逆、两速度扩散各一正一逆）。粗输入另计两次逆变换，每档输出两次正变换。499 档共 427648 次 $64^2$ 实变换。`native` 的输入须另计一次正、两次逆 $256^2$ 变换与面限制。按直接卷积大小，每轨每步还有
$64^2\times 9(2\cdot64+5\cdot64^2+64\cdot120)=1042808832$
次乘加。仅计 FFT 会严重低估网络耗时，尚需在实机同步计时。实际后端可选择其他卷积算法。

## 运行

在本目录运行。已测试 Python 3.12、JAX/JAXlib 0.10.0 和[附加依赖](requirements.txt)。下方的目录准备和安装各只需首次执行。可省略 `--modern`，此时跳过附加新版对照。

~~~bash
export work=/tmp/gp-cfd.0hloznch
export ld="$work/learned" mo="$work/mosaic"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$work/env/bin/python"
"$py" -B -m pip install --no-cache-dir --target="$ld/site" --no-deps --only-binary=:all: -r requirements.txt
"$py" -B prepare.py --directory "$ld" --modern
for x64 in false true; do
    PYTHONPATH="$ld/ported:$ld/site:$mo/vendor_tmp" JAX_ENABLE_X64=$x64 \
        taskset -c 0 nice -n 15 "$py" -B validate.py --directory "$ld"
    PYTHONPATH="$ld/upstream:$ld/site:$mo/vendor_tmp" JAX_ENABLE_X64=$x64 \
        taskset -c 0 nice -n 15 "$py" -B validate.py --directory "$ld" --modern
done
~~~

CPU 上原配置的 [FP32](ported32.json) 和 [FP64](ported64.json) 相对独立 [NumPy 实现](reference.py) 的单步误差分别为 $8.55\times10^{-8}$ 和 $3.82\times10^{-15}$，对单步增量为 $3.74\times10^{-6}$ 和 $1.67\times10^{-13}$。均与 notebook 的单步路径逐位一致。显式绑定后的[新版 FP32](upstream32.json) 和[新版 FP64](upstream64.json) 在该样本上也分别同摘要。另测静止场强迫、交错面守恒、谱往返、损坏文件拒绝与十档计算图编译。跨档状态与首失效步使用人工恒增量替身校验，未运行 LI 的长轨道。

主线程用于 GPU 的路径建议为 `PYTHONPATH="$ld/ported:$ld/site:$mo/gpu13:$mo/vendor_tmp"`，不引入 `$mo/host`。在独立的 GPU 进程设置平台和可见设备，保留 `JAX_DEFAULT_MATMUL_PRECISION=highest`，分进程设置 `JAX_ENABLE_X64=false` 或 `true`。先核查实际后端和版本。GPU 尚未在此验证。

~~~python
import os
import jax
import jax.numpy as jnp
import checkpoint, li

p = li.device_params(checkpoint.load(os.environ["ld"]))
faces = li.make_encoder(mode="coarse")(jnp.asarray(x, dtype=li.complex_dtype()))
stats = li.empty_stats(faces)
assert li.make_step().lower(p, faces).as_text().count("stablehlo.convolution") == 7
ten = li.make_block(5).lower(p, faces, stats).compile()
nine = li.make_block(4, odd=True).lower(p, faces, stats).compile()
for block in [ten]*49 + [nine]:
    z, faces, stats = jax.block_until_ready(block(p, faces, stats))
    # z 为 [B, F, 64, 33]。若需主机观测，使用 jax.device_get(z)。
~~~

以上为接口示意。计时应按统一协议单独包含初值转换、末次同步和所需主机化，先在合成输入上编译。也可直接调用 `z, stats = li.make_rollout(499, "coarse", monitor=True)(p, x)`。全程入口默认关闭监测，仅返回 `z`。分块入口默认开启，必须将整步面速度和累计统计一起传给下一块。
