# 压缩应力对照的独立离线复算

本核验只读本地封存档案，沿用 [reserve 的物理窗与统计判据](../../reserve/independent/PLAN.md)。两组实验使用相同轨道，复算不能构成又一次独立抽样。开发只运行合成测试。

- 先查 `complete.json` 散列、两份登记、全部运行文件的散列与计分封条。`run.json` 中 `code` 路径以 `experiments/transport` 为根。新登记 `input_plan`、运行时旧登记散列、`starts.json` 的 `plan` 都应等于原 `reserve/locked/reserve.json` 的 SHA-256。对照原登记逐个还原全部 24 个标签的实际参数，含 vector 与 lean、混合通道版本及四个未压缩版本。若有 `--starts`，另逐条检查实际送入的 `input.npy`。
- 独立从封存的训练包成员逐轨复算原始起点、输入和观测，编号 270 至 299，轨道内第 99 至 499 档计分。核对分块顺序、衔接、每块计时、切步、全部批位、失败档与掩码、第一档半谱及后续归约量。后续预测不能从壳和矩恢复，无法据此查验每一步内核或独立测量墙钟。
- `recount.py` 按登记逐块计价。每次平流逆变换 2 个，正变换 2 个。NGM4 取 6 逆加 2 正或 4 正，NGM6 取 8 逆加 2 正或 5 正。标记未压缩须为零通道，沿用旧计价。压缩 CN 或 guard 每步五次，四步法每段前三步各四次，接续每步一次，改步长后重新启动。首次四步的门控每次刷新，后续按 `every`。每次门控另计 2 逆加 2 正，折叠时两正换成四条复数线，按 \(4/M\) 个二维实变换计，另报全价。边长 \(M\) 的相对权重为 \((M/M_0)^2\log(M)/\log(M_0)\)，\(M_0=3N/2\)。
- 保留冷启动及含标定的摊销表。重算 50,000 次整轨配对自助区间和登记中的两个首要比较，分别对每档 48 步的压缩 ngm6 和 jh。精度只用共同完整轨道，失败比较计入全体。双方均无失败时无法证明稳定性改善。统计和计分表比对沿用原容差及缺值规则。只在独立计算完成后对照官方数字。

全复频面与实空间路径核对逐项物理量，另用独立半谱路径按计分程序的顺序加总零列和共轭列、壳内功率、梯形积分内点和端点。后者决定严格相等的平局和所有配对表。两路统计与逐轨误差必须在原容差内吻合。对方向不同的逐轨差值保留两份原值和轨道编号，见 `reduction_order.changes`。两路分别计算首要判定，若任一首要判定改变，返回非零退出状态 `sensitive`。不以容差改写胜负。

`selftest.py` 构造一次性合成档案，在无 CUDA 环境用 `host_trace.py` 把本地求解器的建图、步进和门控调用连接到计数器。正式核验也按封存源码逐方法复核不同启动、步长、块长的组合。它检查发出的变换次数，不执行 GPU 指令，也不证明公式等价或速度优势。正式复算程序不导入拟测求解器或主线计分模块。

```bash
cd turbulence-closure/02-cross-disciplinary/experiments/deviator/independent
export work=/tmp/gp-cfd.0hloznch OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
taskset -c 0 nice -n 15 "$work/env/bin/python" -B selftest.py
# 只在正式封存、计分、获准之后运行。cache 指直接存放 tag-000.npz 的目录。
taskset -c 0 nice -n 15 "$work/env/bin/python" -B audit_deviator.py \
  --work "$work" --spool "$spool" --cache "$cache" --starts "$starts" \
  --pinned "$sha256_deviator_lock" --out audit.json
```
