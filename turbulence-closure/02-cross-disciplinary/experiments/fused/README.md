# 合并方环、协方差和对流的求值

[预先规定的实现与调度](PLAN.md) · [209 个不同配置的逐轨数据](data/evaluated.csv) · [汇总](data/summary.csv) · [逐对比较](data/paired.csv)

目标为[Case 1 的短窗主指标](../rollout/README.md)，$N=128$，$T=0.25$。这一轮所有计时在切换 GPU 之前已完成。表中用同一 C++17、单线程 FFTW、绑核 3 的配对线程时间比中位数。对照是直接按直角坐标求导的 NGM6。二者都只看到一个粗初值。没有把真值计算时间计入任一闭合。全部 209 条完成。六个时刻的壳谱、标量与对应归档核对，最大差分别为 $3.64\times10^{-14}$、$1.55\times10^{-14}$。

| 比较 | band 步数 | 直接 NGM6 步数 | band 动能谱误差 | NGM6 动能谱误差 | CPU 比 |
|---|---:|---:|---:|---:|---:|
| 共同步长 | 500 | 500 | 3.491e−6 | 16.992e−6 | 0.228 |
| 12,500 个等价实变换 | 730 | 500 | 3.300e−6 | 16.992e−6 | 0.323 |
| 训练帧标定 CPU 预算 | 1,935 | 500 | 3.169e−6 | 16.992e−6 | 0.882 |
| 匹配参考时间步，仅 3 条 | 2,000 | 2,000 | 2.398e−6 | 17.14e−6 | 0.204 |

前三行各为同一批 20 个起点。一个频率区间的非线性从 14 次实变换减到 11 次，再加 5 次粗解析项，共折算 17.028 个 192² 实变换。直接 NGM6 存储了大量导数数组。将它换成[谐波实现](../harmonic/README.md)后，固定 500 步的实测 CPU 优势消失。故表中的成本不能用于宣称快于优化后的 NGM6。

## 复查

```bash
python -B score_archive.py data
```

此命令从已计算的逐轨评分重新汇总。完整 CPU 复现实验需 C++17、FFTW3 双精度、原始训练和测试文件，以及[参考缓存](../rollout/ARCHIVE.md)。设 `OUT` 为新目录，`DNS` 指向两份 Case 1 文件，`CORE` 取可用的单个核。

```bash
mkdir -p "$OUT"
g++ -std=c++17 -O3 -fPIC -shared -march=native -fno-math-errno -ffp-contract=fast \
    advance.cpp -lfftw3 -o "$OUT/advance.so"
python -B benchmark.py "$OUT/advance.so" "$DNS" "$OUT/records" "$OUT/cache" --cpu "$CORE"
python -B score_archive.py "$OUT/records" --cache "$OUT/cache"
```
