# 平移等变性复查

[理论与提前约定的比较](PLAN.md) · [四工况离线汇总](data/single.csv) · [平移误差](data/shift_summary.csv) · [20 条短窗](data/forecast.csv)

原 band 的带外补全含有非多项式权重。即使后续二次卷积已对保留频率去混叠，有限求积求出的补全仍可能依赖原点。`aligned` 在规范相位中生成带外模，再把它们移回去。`twice` 把生成门权的网格改为 $2N$。前者旨在连续平移等变，后者针对粗网格整数平移。

| 方法 | 80 帧局部能量传输相关 | 12 次整格移动的方环最大相对差 | 4 次非整格的最大差 | 20 条动能谱误差均值 | 终点涡量相对误差均值 |
|---|---:|---:|---:|---:|---:|
| 原 band | 0.920108 | 0.6400 | 0.6617 | 3.491e−6 | 0.028728 |
| 相位对齐 | 0.920293 | 6.72e−13 以下 | 1.96e−13 以下 | 3.534e−6 | 0.028417 |
| 两倍求积 | 0.923132 | 6.15e−15 以下 | 0.3808 | 3.537e−6 | 0.028292 |

完整输运的相对平移误差远小于单看弱方环。在线检查用第 0 帧沿不改变强迫的方向移动 8 个格点。500 步后，涡量相对差由 band 的 0.009750 降至对齐版的 $4.61\times10^{-15}$ 和两倍求积的 $3.60\times10^{-15}$。可见相位修复确实起作用，但对齐的动能谱均值误差反而上升 1.25%。20 条都完成。两倍求积的能量传输相关是查看原测试结果后做的补充，不替换预先选定的 band。

## 归档和复算

`online00.csv` 至 `online03.csv` 由单线程 CPU 计算。切至 GPU 前用第 0 帧的存档检查两种改法和位移后的轨道，七个量最大绝对差 $1.86\times10^{-15}$，见[校验](data/cuda_validation.json)。其余 16 个初值从头在 GPU 上计算对齐与两倍求积，原 band 直接沿用[短窗主归档](../rollout/README.md)。不能把不同后端混算速度比。

在本目录执行 `python -B summarize_symmetry.py data` 即可重建汇总。重做离线评分用 `python -B single_frame.py "$OUT" --dns "$DNS"`。在线需先按[主线](../rollout/ARCHIVE.md)重建 DNS 临时缓存。以下给出独立目录的 GPU 复现路径。保留第 0 帧的 CPU 对照与位移记录，通过 GPU 交叉验证后只对剩余帧启动预测。

```bash
mkdir -p "$OUT"
cp data/online00.csv "$OUT/"
CUDA_VISIBLE_DEVICES=0 python -B gpu_online.py "$DNS/Case1-test.mat" "$OUT" --check
CUDA_VISIBLE_DEVICES=0 python -B gpu_online.py "$DNS/Case1-test.mat" "$OUT" --frames {1..19}
```
