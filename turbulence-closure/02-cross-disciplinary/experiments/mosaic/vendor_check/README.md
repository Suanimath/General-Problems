# Mosaic 的 Kolmogorov 前向基准核对

固定 [Pasteur Labs Mosaic 的提交 230ee5c](https://github.com/pasteurlabs/mosaic/tree/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d)。本目录负责在同一进程中调用上游数值内核、评分器和榜单插值。真实场由调用方提供，接口没有读写参考数据的路径。这里保存的运行记录仅来自 CPU 合成场。

## 调用

从 `experiments/mosaic` 所在目录导入，`upstream` 指向包含 `docs/` 与 `mosaic/` 的固定源码根。用 `api.device.platform` 核实运行设备。GPU 正式计时时应显式要求 `gpu`，避免静默回退。

```python
from time import perf_counter
from vendor_check import Mosaic

api = Mosaic(upstream)
model = "exponax"  # 或 "jax-cfd"
api.prepare(model)
v0 = api.initial(initial128, n)
start = perf_counter()
frames = api.solve(model, v0)
seconds = perf_counter() - start
record = dict(seed=seed, seconds=seconds, **api.score(frames, targets64))
```

`initial128` 为主机 `float32` 单元中心速度 `(128,128,1,2)`，轴顺序为 x、y、单层 z、速度分量。`frames` 和 `targets64` 分别为 `(4,n,n,1,2)`、`(4,64,64,1,2)`。`api.solve(model,v0,steps,every)` 允许小型检查覆盖步数，须整除。默认 `dt=0.01×64/n`，每 `1/dt` 步存一次，总时长 4。四帧由一次连续的原始求解得到。`api.score` 返回 `errors`、`failure`，重放的耗时不能作为求解成本。

- `api.forward(model, truth)` 直接返回上游 `forward` 的 `metrics` 字典，含四个网格和三个种子。`truth` 是已在内存中的 `horizon_times`、`initial_5` 至 `initial_7`、`truth_5` 至 `truth_7`。它会实际重新运行求解器，单独重放已有结果请用 `score`。
- `api.check(metrics)` 执行该实验配置的状态检查，成功返回 `None`，异常返回状态和原因。`api.seconds_per_time(per_seed)` 使用上游剔除首次预热的规则。`api.cost({"label": metrics})` 按原 `cost_to_error` 返回 `{label: entry}`，标签由调用者定义。
- `api.resample(velocity,n)` 接受单帧。`api.laminar(model,n)` 另外执行[层流控制](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/benchmarks/problems/navier_stokes_grid/config.py#L312-L340)，返回末帧及相对解析误差。此处黏度 0.05、时间步 0.002、1000 步，和湍流任务参数分开。

## 可比范围

[_pinned.py](_pinned.py) 对九份上游源码逐文件校验 SHA-256，仅选取具名 AST 节点，保留数值函数的原文、装饰器、嵌套函数、执行顺序。延后解析类型注解。读取 [config.py](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/benchmarks/problems/navier_stokes_grid/config.py#L341-L366) 的物理参数、求解器覆盖项、收敛检查和各输入类中数值字段的默认值。调用原 [make_inputs](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/benchmarks/problems/navier_stokes_grid/physics.py#L21-L82)、`apply`、`_unpack_scalars`、`@eqx.filter_jit apply_jit`。

- [Exponax](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/tesseracts/navier-stokes-grid/exponax/tesseract_api.py#L110-L307) 的二维变量为负涡量，默认 ETDRK2。上游用外力的负旋度注入复谱，保留半格相位，另行恢复速度均值。
- [jax-cfd](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/tesseracts/navier-stokes-grid/jax-cfd/tesseract_api.py#L46-L179) 在 MAC 网格上用中心对流、经典 RK4 和压力投影。单元中心速度与力转至面，拖曳作用于每个阶段，输出时转回单元中心。保留上游整条 `trajectory` 再抽帧的实现。两端均使用黏度 0.002、外力 `(sin(4y),0)` 和拖曳系数 0.1。

[原始评分](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/benchmarks/problems/navier_stokes_grid/kolmogorov.py#L333-L491) 在 32、64、128、256 四档运行种子 5、6、7。各档在 t=1、2、3、4 用带半格相移的频域重采样落到 64²，计算两分量速度相对 L2，截顶 2。某帧非有限时从该帧起均记 2。末时刻最细网格的跨种子中位数为 `error`。首时刻从 64 到最细档的观测阶至少 0.8，且 64 及更细均应无发散。计时丢弃首个种子，用余下成功记录的时长除以 4 后取中位数。[榜单函数](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/docs/scripts/scoreboard.py#L577-L630) 在有效网格间首次跨越[误差 0.1](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/docs/scripts/scoreboard.py#L175-L188)时对误差与成本做双对数插值。若最粗有效网格已达标，仅给成本上界。`cost` 不代替状态检查。

**本地耗时口径。** `prepare` 只导入和绑定求解器。`solve` 计入主机构造输入、传输、原生 JIT 调用、`jax.block_until_ready` 以及 `jax.device_get` 快照回传。初值重采样、评分和载入模块在计时外。宿主代码用 JAX CPU，求解器用进程默认设备。调用者还应保证开始前没有别的未完成设备工作。这里用内存调用替换 Tesseract、Docker、HTTP、Pydantic 校验和参考文件读取，去掉 CLI 元数据注册。接口只回传评分所需的快照。`solve` 对执行错误抛异常，`forward` 经原 `safe_apply_with_state` 记录失败。未实现容器的超时终止。由此得到的本机耗时只宜与同机同进程口径比较。单个前向实验不覆盖 Mosaic 的层流和梯度等其他检查。

## CPU 合成核验

[求解器依赖](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/tesseracts/navier-stokes-grid/exponax/tesseract_requirements.txt)和 [jax-cfd 依赖](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/tesseracts/navier-stokes-grid/jax-cfd/tesseract_requirements.txt)锁定 JAX 0.10.0。下面命令在已有 Python 3.12、NumPy 2.5.5、SciPy 1.18.1、ml_dtypes、opt_einsum、Matplotlib 的环境中创建独立 CPU 目标目录。`UP` 是上述源码根，`T` 是自选临时目录，`PYTHON` 指向该环境的解释器。

```bash
"$PYTHON" -m pip install --no-cache-dir --no-deps --no-compile --target "$T" \
  jax==0.10.0 jaxlib==0.10.0 equinox==0.13.8 exponax==0.2.0 jax-cfd==0.2.1 \
  jaxtyping==0.3.11 typing-extensions==4.16.0 wadler-lindig==0.1.8 tree-math==0.2.1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$T:$PWD" taskset -c 0 nice -n 15 "$PYTHON" -B -m vendor_check.validate "$UP"
```

[CPU 合成记录](synthetic.json) 的两项原生端点均只在 32² 运行。非零均值叠加四阶剪切流，8 步对照连续谱与 MAC 离散扩散符号各自的解析递推，最大绝对残差分别为 2.28×10⁻⁷ 和 4.22×10⁻⁸。另核对非线性初值和静止起步的层流控制。`mock_forward` 只向原始评分器提供已知误差的构造数据，`mock_cost` 使用虚构耗时。两者均不代表性能。

[宿主依赖](https://github.com/pasteurlabs/mosaic/blob/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/requirements.txt#L93-L110)在 Python 3.12 锁 JAX 0.12.1。单进程合成测试统一用求解器版 0.10.0，另在已有的 [0.12.2 CPU 环境](synthetic-score-0122.json)以 `--score-only` 复查。后者的 128→256 解析模态重采样最大残差为 1.49×10⁻⁷，前者为 1.19×10⁻⁷。正式复核应让各方法共享预处理和评分版本，并公布实际版本。独立评分进程可仅安装宿主 JAX 与 NumPy。若使用 CUDA，需另配与 JAX 0.10.0 匹配的插件，保留 CPU 后端和 `JAX_ENABLE_X64=0`，记录所用驱动及运行库。此目录的合成记录不包含 GPU 测试。
