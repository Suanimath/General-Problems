# Case 1 初始分布与 12 条长轨道

[方案](PLAN.md) · [逐条完成和成本](data/attempts.csv) · [时间记录](data/history.csv) · [每条及合并均值](data/means.csv) · [分壳谱](data/shells.csv) · [初值变异](data/initial_spread.csv)

全部 12 条 $128^2$ LES 达到 $T=50$。四法各 3 条、每条 10 万步，均未触发设定的失败条件。这只给出了四法共同的生存记录。**没有失稳率优势。** 此处的参照为 20 个测试初值的等权分布，不是同一物理时段的 DNS。下表按方案先在 $25\le t\le50$ 上梯形平均，再汇总 3 条起点。谱距离作用在 1 至 64 壳。高壳比例含角点。

| 方法 | 动能 | 拟涡能 | 拟涡能高壳占比 | 动能谱距离 | 拟涡能谱距离 |
|---|---:|---:|---:|---:|---:|
| 20 个初值 | 1.0253 | 11.1397 | 1.285% | 0 | 0 |
| 选中的 3 个初值 | 1.0917 | 12.1473 | 1.254% | 0.18328 | 0.15804 |
| NGM4 | 1.0880 | 12.0803 | 2.364% | 0.20964 | 0.12658 |
| NGM6 | 1.0985 | 12.2845 | 2.339% | 0.08505 | 0.09649 |
| LL | 1.0222 | 11.1848 | 2.429% | 0.04946 | 0.04655 |
| band | 1.0803 | 11.7676 | 1.647% | 0.09571 | 0.08885 |

band 的高壳拟涡能最接近初始分布，但仍偏高。LL 的两项谱距离最小。任取 3 个不同初值形成的 1,140 组三元组，动能谱距离的第 5、50、95 百分位为 0.077、0.177、0.328。这个量级提醒读者，仅比较这类分布距离很容易受小样本影响。

## GPU 交接与审计

[原 CPU 程序](simulate.py)已写出下标 0 的四法和下标 9 的 NGM6。在后者的 10 万步数据与完成标记完整写出后，中断 CPU 循环。在用户要求的[双精度校验](../gpu/validation.json)通过后，下标 19 的全部四法和下标 9 的剩余三法由 [GPU](../case1_cuda/) 接手，各自从同一初值启动。没有拆分单条轨道或跨设备续接状态。顶层表格保留原始后端。仅下标 19 的 GPU 同法四条推进耗时分别为 NGM4 49.34、NGM6 73.21、LL 61.98、band 142.03 秒，硬件共享，未用来作端到端加速结论。

`summarize_long.py` 复算谱、时间和预算一致性，重复的轨道会报错。第 500 步与[短窗](../rollout/README.md)核对，9 条同设备的状态哈希完全一致。3 条跨设备的标量绝对差最大为 $7.11\times10^{-15}$。以后的非线性放大会导致混沌轨道分叉，不能据此推断 10 万步的逐点误差。

```bash
python -B summarize_long.py data
python -B -m pytest -p no:cacheprovider -q test_long.py
```

新的纯 GPU 复算可从 `experiments/` 逐帧执行以下命令，`OUT` 指向新的输出目录。GPU 数值与 CPU 存档分开保存，对比长期统计时需注明硬件。

```bash
for i in 0 9 19; do
    CUDA_VISIBLE_DEVICES=0 python -B -u gpu/reproduce.py --dns-dir "$DNS" \
        --out "$OUT/long$(printf '%02d' "$i")" --mode long --frames "$i"
done
mkdir -p "$OUT/stats"
cp long_run/data/initial.{npz,json} "$OUT/stats/"
python -B long_run/summarize_long.py "$OUT/stats" --cuda "$OUT"
```
