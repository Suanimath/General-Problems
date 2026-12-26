# Mosaic 的 Exponax 谱域步进对照

只覆盖 Mosaic v0.4.0 的二维 `forward/kolmogorov`，供比较预先准备后的前向开销。上游提交 `230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d`。通过 [原适配器](../../mosaic/vendor_check/adapter.py) 验证源码摘要和软件版本，保留原适配器作为另一条独立计时路径。这里的实现没有改动上游。

## 调用

从 `experiments/mosaic3` 导入包。`native` 是已构造的原 `Mosaic` 实例，也可直接传入上游源码根目录。`v0` 是主机 NumPy float32，形状 `(N,N,1,2)`，依次为 x、y、z、速度分量。

```python
from optimized import FourierMosaic

solver = FourierMosaic(native)
plan = solver.plan(v0.shape[0])
snapshots = plan.solve(v0)
# 下面的调用使用同一缓存，参数约定与原适配器相同
snapshots = solver.solve("exponax", v0, steps=None, every=None)
```

- `plan` 按 `(N, steps, every)` 缓存并同步构造固定的 Exponax 步进器、强迫谱和平均强迫。首个 `solve` 触发前向 JIT 编译。缓存只含固定配置，不含之前的输入或结果。`steps` 和 `every` 要求为正整数，后者整除前者。
- `solve` 每次都输入一份速度，等待完成并返回主机 float32 数组 `(steps//every, N, N, 1, 2)`，不含初始时刻。计时可单列构造、预热和交错重复的主机到主机耗时。
- 若单独比较设备时间，`plan.run(device_v0)` 是 JIT 函数，返回设备数组。对每次结果显式调用 `.block_until_ready()`。在各参赛程序中应采用同一计时边界。原适配器每次仍构造输入并传强迫，本实现把固定部分提到计时外，应注明这一差别。

## 参数与变更

1. 物理参数来自 `mosaic/benchmarks/problems/navier_stokes_grid/{config,physics,kolmogorov}.py`。调用原 `_inputs` 及上游 `_unpack_scalars`。边长 2π，黏度 0.002，净线性率 −0.1，时间步 0.64/N，标量按原路径先经过 float32。默认在 1、2、3、4 输出。
2. 沿用 `mosaic/tesseracts/navier-stokes-grid/exponax/tesseract_api.py` 的速度与涡量转换。对初始速度减均值，状态取负涡量。对单元中心采样强迫 `(sin(4y), 0)` 取负旋度的 complex64 半谱并注入，保留半格相位。均值仍单独按线性率和平均强迫演化，仅在恢复输出速度时加回。
3. 用 Exponax 0.2.0 的 `KolmogorovFlowVorticity`，默认 2/3 去混叠与单位圆 16 点 ETD 系数，原 ETDRK2 每步两次非线性求值。`exponax/_base_stepper.py` 的 `step` 在 `step_fourier` 两侧分别做正逆实变换。这里直接连续调用原 `step_fourier`，只在初始时做一次实正变换，再对每份快照做实逆变换。每个输出都用原 `_vorticity_to_velocity`，输出处不重启积分。精确算术下对实场的合法半谱，成对逆正变换为恒等映射。单精度下固定数组预计算、编译融合和省去的往返都可能改变末位，不能由单步核验推出长期轨迹等同。

## 工作量与 CPU 单步复验

[verify.py](verify.py) 对原 `apply` 和准备后的 `plan.run` 合成抽象输入跟踪 JAXPR，按 `scan` 长度和批维展开二维变换次数，仅对合成场实际执行单步。[synthetic.json](synthetic.json) 保存逐项结果。令 S 为步数，F 为输出数。表中原版含强迫处理，优化版不含一次性的构造期。构造强迫另需 2 FFT、1 IFFT 和 1 RFFT。

| 计算图 | FFT | IFFT | RFFT | IRFFT |
|---|---:|---:|---:|---:|
| 原版 | 4+F | 2+2F | 3S+1 | 9S |
| 准备后的谱域版 | 2+F | 1+2F | 2S+1 | 8S+F |

其中 `nonlin_fun/_vorticity_convection.py` 每次非线性调用含 4 个逆实变换和 1 个正实变换。两边剔除强迫后，减少的实变换数为 2S−1−F。JAXPR 是编译器优化前的运算计数，不能直接折算为 GPU 耗时。

JAX/JAXlib 0.10.0、Equinox 0.13.8、Exponax 0.2.0。每档实际执行静止、非零均值混合波、叠加含 Nyquist 高频条带三种合成初值各一步，与原版比较。静止场另对照解析速度 `u=sin(4y)(1−exp(−0.132t))/0.132`、`v=0`。四档静止场均与原版逐值一致。

| N | 只跟踪的默认 S | 三例最大绝对差 | 三例最大相对 L² 差 | 静止起步相对解析 L² 差 |
|---:|---:|---:|---:|---:|
| 32 | 200 | 5.96e−8 | 5.08e−8 | 2.06e−7 |
| 64 | 400 | 5.96e−8 | 1.82e−8 | 2.58e−7 |
| 128 | 800 | 5.96e−8 | 2.08e−8 | 3.50e−7 |
| 256 | 1600 | 5.96e−8 | 1.11e−8 | 1.31e−7 |

本目录复验从仓库根运行，不读真实初值、预测或评分，不使用 GPU。

```bash
cd turbulence-closure/02-cross-disciplinary/experiments/mosaic3/optimized
work=/tmp/gp-cfd.0hloznch
mo="$work/mosaic"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' JAX_ENABLE_X64=false
export PYTHONPATH="$mo/vendor_tmp:$mo/gpu13:$mo/runtime13/py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD"
nice -n 15 taskset -c 7 "$work/env/bin/python" -SB verify.py --upstream "$mo/upstream"
```
