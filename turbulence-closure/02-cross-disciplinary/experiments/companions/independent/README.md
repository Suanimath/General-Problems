# Google LC、EPD 的独立单步参照

针对[登记版本](../REGISTER.md) 4311209。此目录仅用 CPU NumPy、合成面速度和两份已下载的指定模型。没有读取真实输入、未来、预测、计时或成绩。没有运行 JAX、GPU 或原生求解器。主线另做了 [FP32 JAX-CFD 与本参考的合成单步对照](../validation/oracle-host.json)。

## 重现与交换

在 `experiments/companions` 中运行。`--pairs` 指向新文件，不覆盖已有文件。若不需要导出合成数组，可省略这个选项。

```bash
work=/tmp/gp-cfd.0hloznch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
taskset -c 0 nice -n 15 "$work/env/bin/python" -B independent/selftest.py --weights "$work/auxlearn"
taskset -c 0 nice -n 15 "$work/env/bin/python" -B independent/oracle.py --weights "$work/auxlearn" --pairs "$work/auxlearn/pairs.npz"
```

- [oracle.py](oracle.py) 的 `synthetic()` 返回面速度 `faces`，布局 `[4,2,64,64]` 为样本、速度分量、$x$、$y$。输入为 FP32。依次是零场、解析流函数积分的严格带内混合模、含零斜率的阶梯剪切、含散度扰动的压力投影测试。后两项只为检验数值分支。流函数使用 $(u,v)=(\psi_y,-\psi_x)$，面偏移 $(1,\frac12),(\frac12,1)$。FP32 舍入使第二项有微小散度。
- `step(key, x, params)` 取 `lc` 或 `epd`，接受单样本或一批。原始权重升为 FP64 计算。`np.load(...,allow_pickle=False)` 得到 `faces`、`lc`、`epd` 三个同形数组，后两项为 FP64 的一次整步输出。与各原生模型比较时直接输入相同 `faces`，逐样本比较两面速度，另比增量和散度。不要再经旋度或插值往返。
- `diagnose(x)` 返回按样本的 `div_rms`、`grad_rms`、`ratio`、两分量空间均值 `mean` 与 `mean_speed2`。若 $D_j^-$ 表示除以网距的后向差分，前两项为
$$
\sqrt{\langle(D_x^-u+D_y^-v)^2\rangle},\qquad
\sqrt{\langle\textstyle\sum_{j=x,y}[(D_j^-u)^2+(D_j^-v)^2]\rangle}.
$$
比值在零分母时记 0。周期差分的分部求和使分母平方等于分子平方加 $\langle(D_x^+v-D_y^+u)^2\rangle$。因此比值在 $[0,1]$。这是面速度散度诊断，和输出低通涡量的定义要区分。

## 独立算法

只共享[静态数值读取器](../objects.py)及其清单，先查三份源文件散列与对象的固定长度、SHA-256。[自检](selftest.py)另用 `pickletools.genops` 比对惰性字段中的层名、形状、C 顺序、数值字节和 $\delta t=\pi/448$。不调用反序列化，也不执行配置字符串。方程对照 [JAX-CFD 0.1.0](https://pypi.org/project/jax-cfd/0.1.0/) 中 `ml/equations.py`、`ml/towers.py`、`base/interpolation.py`、`base/equations.py` 与[本地参数声明](../bindings.py)。所有卷积均为周期 HWIO 互相关。

**LC。** 输运分量 $c$ 在方向 $d$ 的右面速度 $a$ 为速度分量 $d$ 沿 $c$ 正向的两点平均。取该方向前向差 $\Delta$，上风侧相邻差 $s$。若 $s\Delta>0$，在上风值上加 $\mathrm{sign}(a)(1-|a|\delta t/h)s\Delta/(s+\Delta)$，否则不修正。此式等价于 van Leer 限制的 Lax–Wendroff。乘 $a$ 后取负后向散度。和 $(\sin4y,0)-0.1(u,v)$ 一起显式前进，$h=2\pi/64$，强迫在第一分量的半格 $y$ 处。令 $d_j=(1-e^{-ikh})/h$ 为各轴差分符号。对非零模施加
$$
(I-d^*d/|d|^2)/(1+0.001\,\delta t\,|d|^2).
$$
零模保留。这一步将压力投影和隐式扩散合并作参考，原生计费仍按 3 正 3 逆。得到 $U^*$ 后，七层 $3\times3$ 卷积作用于 $0.2 U^*$，六个隐藏层各接 ReLU。网络输出乘 0.01 直接加至 $U^*$，不再乘步长或投影。

**EPD。** 编码器零隐藏层，实际为单个 $3\times3$ 输出卷积。四个处理块各有三层 $3\times3$ 卷积，膨胀率为 1、2、1，前两层接 ReLU。仅前三个块加跳连。解码器为 $5\times5$、ReLU、$3\times3$。网络增量作为加速度与同一强迫、拖曳一起显式 Euler 更新，无额外压力投影或黏性步。LC、EPD 每样本每步的直接稠密卷积分别为 764,411,904 和 2,240,806,912 个乘加。

[单核结果](selftest.json)记录输入字节摘要、44 个张量、通量限制器、剪切解析解、周期平移、逐层卷积和残差检查。四组输入的 LC 基求解器绝对散度 RMS 至多 $2.1\times10^{-15}$。加入网络后，带内混合模的散度比约 0.00597，EPD 为 0.00714。这些是合成的单步量，不能推断实测轨道稳定性。

