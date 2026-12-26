# 以当前方环重建校准方形层

[系数表](layers.csv)与[原表](../fit/layers.csv)列名相同，按数据源、网格、方法和方形层编号索引。每个组合含从 0 到 $N/2-1$ 的全部层，零层取 `gain=1`、`extra=0`，共 448 行。参数只来自 [Case 1 训练集](../training.py)的第 0 至 99 帧及 [KF256 验证轨道 0](../../edge/transfer.py)的第 10 至 499 帧。未读取测试集或其余验证轨道。此次只测瞬时非线性项，没有时间积分。

## CPU 接口及回归

`from ring_profile import raw_bracket` 后调用 `raw_bracket(w, "ring")` 或 `raw_bracket(w, "line")`。输入为反滤后的可见涡量 $W$，按 [y,kx] 排列，形状为 $(N,N/2+1)$，双精度、正向 FFT 按网格面积归一化。输出为同格式的 $J=J_{\rm vis}(W+z)$。每次调用都刷新方环，输出尚未乘层系数、外滤波或加物理线性项。

- [ring_profile.py](ring_profile.py) 复用[相位对齐和门控](../../climate/cuda/line_reference.py)，对应 [CUDA Fast](../../climate/cuda/operators.cu) 的 `analyze` 至 `crop`。以两个方向的相邻模态相关确定相位及弱信号衰减，在去相位坐标中重建并计算 $\psi_x\omega_y-\psi_y\omega_x$，裁去粗 Nyquist 后恢复相位。Fast 的门控分母正则量由 Parseval 等价地写成两个分量平方和的空间平均除以 16。
- 令 $K=N/2$。`ring` 的求积网格为 $25N/16$，外带为 $K\leq\|k\|_\infty<17K/16$。`line` 只保留 $\|k\|_\infty=K$，以 $3K$ 个点求积。二次卷积在 $2K$ 处可折返至 $-K$，它和 $+K$ 均被方形投影剔除。
- [calibrate.py](calibrate.py) 使用 [transfer.jacobian](../../edge/transfer.py) 计算充分补零的细场非线性投影 $J_*$。同一可见方形层上记 $M=J_*-J$，以共轭加权的实内积构造九项统计。保留 $\langle W,J\rangle$，它在补带后通常非零。调用 [coefficients](../profile_fit.py) 的 `joint` 选项，最小化 $\|M-(\gamma-1)J+aW\|^2$，取 $0.5\leq\gamma\leq1$、$a\geq-0.05$。模型为 $\dot W=\gamma J-aW-\nu|k|^2W-\alpha W+f$。黏性、阻力和外力在两边相消，未进入拟合。Case 1 与 KF256 的 $\nu$ 分别为 $1/20000$ 和 $10^{-3}$。

## 交叉检查

下表为前半段拟合、后半段评估时，相对原可见带 `joint` 的非线性残差平方和降低比例。两种重建会改变 $M$，因此直接比较残差，不能直接相减各自的解释比例。Case 1 的分界帧为 50，KF256 为 255。全量系数取各自所有允许帧。分段检查只是同一数据源内的诊断。

| 数据源 | N | ring | line |
|---|---:|---:|---:|
| Case 1 | 32 | 2.45% | 1.89% |
| Case 1 | 64 | 20.13% | 15.12% |
| Case 1 | 128 | 35.77% | 23.15% |
| KF256 | 32 | 7.21% | 7.01% |
| KF256 | 64 | 27.06% | 20.47% |
| KF256 | 128 | 28.74% | 19.19% |

[分段结果](check.csv)还列出反向分段及同样本回代。其 `flux` 为 $-\langle W,M\rangle$。[完整收支](diagnostics.csv)中的 `true_Z` 是 `flux` 减 `WJ_mean` 得到的真实总拟涡能损失，后者与原可见带训练结果相差至多 $5.56\times10^{-16}$。全量回代时逐层平均拟涡能约束的最大绝对偏差为 $5.56\times10^{-17}$。所有回归均未触及 $a$ 下限。平均动能损失并未被约束，全量回代均低估该项，Case 1 最大低估 14.78%，KF256 最大低估 3.24%。这些结果不能证明长期精度或稳定性。

## 复现

从本目录运行，第一条命令生成三份 CSV 及[训练指纹](training.json)，第二条运行 CPU 检查。

```sh
nice -n 12 taskset -c 7 python -B calibrate.py "$WORK/dns" "$WORK/kf/dev-first"
nice -n 12 taskset -c 7 python -B -m pytest -q -W error -p no:cacheprovider test_ring_profile.py
```

[13 项检查](test_ring_profile.py)包括独立按 CUDA 算式重算、连续平移、弱相位与零场、折返 Nyquist、两倍网格对照、已知参数回归及原收支。六个网格与方法组合的合成场上，两种 CPU 实现的最大绝对差为 $1.48\times10^{-15}$。这里未直接运行 CUDA。
