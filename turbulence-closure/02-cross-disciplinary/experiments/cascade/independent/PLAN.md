# 50 轨道独立复算

以 `058aa73c25bc4241390bf4c4bbcc8fe2f8dfd888` 的[登记](../REGISTER.md)为准。新目录复用 [reserve](../../reserve/independent/PLAN.md)、[deviator](../../deviator/independent/PLAN.md) 及后续独立 CPU 模块。分别固定[主程序来源](sources.sha256)与[复用工具](independent.sha256)。复核器只从已封存材料离线计算，不发网络请求、不执行求解器。

## 使用

在 `experiments/cascade` 运行。`$cache` 与 `run_tail.py predict --cache` 同为父目录，工具自动追加 `next50/`。`$spool` 只指向新成员压缩缓存父目录。`$starts` 是新 50 条初值目录，`$reserve` 是旧 30 条初值目录或其中的 `starts.json`。`$pinned` 必须使用正式运行前独立保存的 `locked/next50.json` SHA-256。

```bash
export work=/tmp/gp-cfd.0hloznch CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c "$cpu" nice -n 15 "$work/env/bin/python" -B independent/selftest.py -v
```

评分全部完成后才可执行正式复核。默认结果目录 `results/next50/`。省略 `--reserve` 时若旧结果目录中也没有该收据，不能独立确认跨该组的查重。见 `provenance.all_previous_checked`。

```bash
taskset -c "$cpu" nice -n 15 "$work/env/bin/python" -B independent/audit_tail.py \
  --work "$work" --spool "$spool" --starts "$starts" --cache "$cache" \
  --reserve "$reserve" --pinned "$pinned" --out independent/report.json
```

## 核验边界

1. 配置锁、预测收据与 `statistics.sha256` 必须先通过。再核数字门槛 348 条、训练粗场层矩、收支、124 项筛选和 45 项完整配置。从开发轨道 0 重算 10–499 帧的转置双精度输入摘要、八段滤波输入及第 250 帧探针。核对旧可见统计的 Git 对象标识、双收支及新旧费用。原始 GPU 分批粗场的位级摘要和 Case 1 输入只核收据。相邻链推导与六组历史档案另审。
2. 把变步方法按前六档和其余档分成两个独立启动的常步长段。对原独立程序中的种子、步数、失败时间、监控量与存活掩码只做局部表达式替换。每个实际段形状用空核调用追踪压缩方案，再与独立公式核对。检查 4,545 个块的交错顺序、启动、交接、全批费用和失败，完整折叠计费作敏感性。`li_by_horizon` 报告从 0 到每档的累计变换相对于 LI 下界的最大比值、超支档数和最后超支位置。筛选只取 499 档整窗判据。
3. 用 [blind](../blind/README.md) 完整流式复核 50 条原档。核对可见首帧与原始首帧查重、逐块摘要散列、首档复谱、统计矩、壳谱、积分、条件精度、精确检验、50,000 次按轨配对、三预算、前沿及 924 项含标定的部署费用。`reliability` 按全 50 条计算 0.10、0.15、0.20 达标率和配对差。若有起点重复，`deduplicated` 按登记重复清单剔除后另算，仍沿用实际完整批次费用。
4. 结构或散列错误直接停止。`mismatch` 表示数值或表格不一致，`sensitive` 表示求和顺序改变主判决，两者非零退出。`ok` 只表示复算一致。缓存无法重建除首档以外的预测场，也不能复测设备时间。时间、启动与保护数据按封存账本核算。未发现失效不能证明更稳定。

