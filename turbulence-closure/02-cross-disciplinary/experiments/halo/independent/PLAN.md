# Halo 独立复算

登记基点 `63ada287b67c94d896d01f88eec39477dc79117e`。本目录不导入主流程，不执行 GPU、训练或求解器。复用 [reserve](../../reserve/independent/PLAN.md) 的流式源、校验和统计，与 [deviator](../../deviator/independent/PLAN.md) 的双套求和及计费。源锁见 [sources.sha256](sources.sha256)。合成自测不读取本轮或既往成绩、配置锁或真实场。

## 运行

在 `experiments/halo` 执行。`$cpu` 为获准的单个逻辑核。`$spool` 为含完整分段的 reserve 压缩缓存，`$cache` 是 `run_memory.py predict --cache` 的参数，`$starts` 是 reserve 首档目录。`$pinned` 必须是开跑前单独确认的 `halo/locked/reserve.json` SHA-256。正式命令须在评分全部完成后运行。

```bash
export work=/tmp/gp-cfd.0hloznch CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c "$cpu" nice -n 15 "$work/env/bin/python" -B independent/selftest.py -v
taskset -c "$cpu" nice -n 15 "$work/env/bin/python" -B independent/audit_memory.py \
  --work "$work" --spool "$spool" --cache "$cache/reserve" --starts "$starts" \
  --pinned "$pinned" --out independent/report.json
```

默认使用 `locked/reserve.json` 和 `results/reserve/`。先核已评条件、封存散列、源码、开发选择和计费。独立计算后再读主表数值。结构、散列或前置条件不符直接报错。表格差异记 `mismatch`，求和顺序改变主要判决记 `sensitive`，两者均为非零退出。`ok` 表示复算一致，允许研究假设本身未通过。

## 范围

- 从两半层矩重算 588 个参数行、54 个诊断行、原裸层 12 项对照，核查两次标定收费、18 条 CPU 对照及 111 条门槛记录。按固定排列、八窗失败、删一最坏、无请求、首档和 0.002 规则重选 24 项，核对缺省分支和 36 项完整配置。开发输入以原验证计划散列为准。
- 复核每个分块的排列、前六档与转移、失败时间、修正监测和全员费用。对压缩方法以本地已锁定的 Python 调度片段配空核记录变换。新方案每轨两逆两正共 `4 × (505k + 18)`。按 `amortized.csv` 保守口径给 13 × 35 组对照另计标定与启动，另报双方均计标定的 `cold_halo_over_vector`。开发、共享编译和重启另列。
- 以原压缩档逐轨读取真值，核对原粗场、首档、连续性摘要和缓存各块散列，按 99–499 档重算壳谱、矩、误差、截尾、前沿、配对和原两个常规基线判决。`memory.csv` 只针对 `halo` 与 `vector`。两者均须 30 条可计分，墙钟、设备时间与等价变换均严格下降。50,000 次整轨配对抽样，比较 `vector` 减 `halo`。95% 下限严格大于 −0.01 才满足容差，严格大于零才判改进。主表和复算值分别验严格边界。若候选重复，还检查逐块非计时记录与逐轨记录完全一致。
- 无开发细场重放或独立硬件计时。逐块缓存只存首档复谱与其后摘要，不能由此重新得到每个预测场、全谱散列、隐谱演化或 GPU 内核实况。缩减缓存散列、正式首档、同配置重复和门槛能约束部分偏差。更高长期精度与更高存活率分开报告，零失败不能推出稳定性更优。
