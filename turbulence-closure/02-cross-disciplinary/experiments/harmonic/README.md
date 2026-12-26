# 把 NGM6 也优化后的比较

[理论](../../HARMONIC.md) · [协议](PLAN.md) · [同轮加速](data/acceleration.csv) · [全部计时与精度](data/evaluated.csv) · [汇总](data/summary.csv) · [分指标差](data/gains.csv)

**优化 NGM6 改变了成本结论。** 同轮中，旋转谐波 NGM6 相对直角坐标实现在 20 个起点逐个更快，CPU 配对时间比中位数 0.172，墙钟比 0.153，轨道场相对差不超过 $4.21\times10^{-16}$。NGM4 的 CPU 比为 0.438。减少缓存占用和内存读写是可能原因，计时不能分离各因素的贡献。

下表均为 Case 1、$128^2$、$T=0.25$。各项覆盖相同的 20 个初值，四档有重叠，共 320 条实际积分，全部完成。采用[合并计算的 band](../fused/README.md)。CPU 比和墙钟比分别是同一起点上 band 所耗时间除以谐波 NGM6 后的中位数，CPU 实验在 GPU 迁移前完成。

| 方案 | band 步数 | NGM6 步数 | band 动能谱误差 | NGM6 动能谱误差 | CPU 比 | 墙钟比 |
|---|---:|---:|---:|---:|---:|---:|
| 相同步长 | 500 | 500 | 3.491e−6 | 16.992e−6 | 1.156 | 1.136 |
| 名义 9,500 次 | 555 | 500 | 3.421e−6 | 16.992e−6 | 1.368 | 1.407 |
| 名义 12,500 次 | 730 | 655 | 3.300e−6 | 17.20e−6 | 1.309 | 1.237 |
| 训练帧标定 CPU 上限 | 360 | 500 | 3.852e−6 | 16.992e−6 | 0.880 | 0.781 |

最后一行在训练初值上依据[独立校准](data/calibration.csv)提前选定步数。即使 band 只走 360 步，动能谱相对误差仍约低 77.3%。但在相同步长和两种名义变换档均未通过实际时间限制。这促使后续[按时间外推闭合](../multirate/README.md)，并在[长时实验](../climate/PLAN.md)用优化后的谐波基线、实测 GPU 事件与整段墙钟同时判定开销。

## 复查

在本目录执行 `python -B evaluate.py data` 重建汇总。完整 CPU 复现实验的环境、变量、文件与[参考缓存](../fused/README.md)相同。

```bash
mkdir -p "$OUT"
g++ -std=c++17 -O3 -fPIC -shared -march=native -fno-math-errno -ffp-contract=fast \
    harmonic.cpp -lfftw3 -o "$OUT/harmonic.so"
python -B trial.py "$OUT/harmonic.so" "$DNS" "$OUT/records" "$OUT/cache" --cpu "$CORE"
python -B evaluate.py "$OUT/records" --cache "$OUT/cache"
```
