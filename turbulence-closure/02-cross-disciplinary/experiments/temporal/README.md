# 时序检验的复算入口

[登记方案](PLAN.md)先于代码和真实数据核验。[补充方案](ADDENDUM.md)在打开成绩前增加了 `deviator` 和 `alternating` 的预留组。本程序只在 CPU 上分析既有轨道。四项[合成测试](selftest.py)覆盖变幅、相移、偶数档中点、解析 Fourier 模、失败轨道、被改动的预测与评分锁，以及四组共用预留参考的先后顺序。

在本目录运行。外部数据只在明确授权、对应窗口完成预测和评分后使用。`seal` 只核对登记与评分记录，不解开预测或逐档参考。`run` 先复核锁，才读取对应组的缓存。`replay` 只用本目录的小型结果复算表格。

~~~bash
export work=/tmp/gp-cfd.0hloznch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
temporal_cpu() { taskset -c 0 nice -n 15 "$work/env/bin/python" -B "$@"; }
temporal_cpu selftest.py -v
~~~

下例的 `key`、`audit`、`cache` 分别指组名、独立审核 JSON 文件路径、**直接包含** `tag-000.npz` 等逐块记录的目录。正式评分路径固定为 `../阶段/results/组名`。独立报告存在时指定 `--audit`。暂缺时可省略并检查输出的审核状态，省略不会替代独立审核。transport 的审核须包含 `--compare`，其余审核须为 `ok`。锁一旦生成，不允许换档重用。

~~~bash
temporal_cpu analyze.py seal "$key" --audit "$audit"
temporal_cpu analyze.py run "$key" --work "$work" --cache "$cache"
temporal_cpu analyze.py replay "$key"
~~~

- `transport/extended` 使用缓存下的 `observed/`。`transport/whole` 在校验原文件和每轨 SHA 后，从 `$work/kf/v_vort_test.npy` 分块独立重算。没有联网步骤。
- `match/stationary`、`match/reserve` 及已执行的 `match/stationary64`、`match/reserve64` 只取本组 `reference_inputs.npz` 的 `shells` 和 `moments`。文件按整体校验，不解开初始场、首档场或 LI 原始输出。
- `reserve/reserve`、`deviator/reserve`、`alternating/reserve` 须先封存 `match/reserve` 的评分锁，再封存本组。上述 `run` 须追加 `--match-cache "$match_reserve_cache"`，值为包含 `reference_inputs.npz` 的那个目录。两组必须有相同初值与逐轨参考散列，复用参考还须通过本组三段官方均值核对。

每组的 `results/<key>/summary/` 包含以下结果。

| 文件 | 口径 |
| --- | --- |
| `means.csv` | 各方法自身全部完成者。`V2` 至 `V64` 是结构函数值，`mean_change` 是有符号半窗变化，`constants` 为无涨落序列数 |
| `pairs.csv` | 登记主方法对每个对手，在各自共同完成者上重算误差与配对区间。`gain` 为对手误差减主方法误差。`macro` 只在四个物理量间等权 |
| `noise.csv` | 同一窗口的真实参考轨道之间的有序异轨距离，展示自然涨落。不能与失效率互换 |
| `tracks.npz` | 方法、轨道及维度标签，每轨误差、标准差、漂移和延迟曲线，失败位置为 NaN。仅保留噪声的分位摘要 |
| `integrity.json` | 组名、评分锁、参考、统计程序和输出摘要 |

`full` 表示所有计分档，`even` 表示相对偶数档。分布与结构函数距离更小只说明时间统计更接近。存在失败时，条件样本可能有选择偏差。全员完成时，亦不能由这些距离声称稳定性更好。

## 已记录的时间统计

[验证外推](results/transport/extended/summary/pairs.csv)和[完整测试档](results/transport/whole/summary/pairs.csv)通过评分锁、独立报告与三段均值的复核。时间平均谱的改善并不保证漂移同步改善。按四个物理量等权平均，`strip` 相对 NGM6 在验证窗 13 对上的漂移误差由 0.36182 增至 0.58544，差的 95% 区间 [−0.37403, −0.05148]。测试全档 15 对则为 0.23869 → 0.29146，差的区间 [−0.16158, 0.06417]。详见[完整比较](../transport/README.md)。两个窗口的 `integrity.json` 保留最初计算的程序摘要。后续兼容版本已离线复算两套表格。

[三组补充窗口](MORE.md)沿用同一组物理量、延迟、中心化、插值和重抽样算法。`halo/reserve` 需要 `match/reserve` 的 `--match-cache`。`li50/next50` 从本组缓存得到真实逐帧量，`cascade/next50` 通过其 `--match-cache` 获取同一份记录。预报缓存彼此隔离，评分锁还独立核对分组、初值和全部参考轨道 SHA。运行 `python -B selftest.py` 可复算五项合成试验，包括 50 路及共用参考被改后的拒绝路径。

