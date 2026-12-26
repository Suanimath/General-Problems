# 预留组的独立 CPU 复核

本目录的[方案](PLAN.md)和脚本在目标成员开封前完成。以下数值均属合成测试或静态排程，没有预留轨道成绩。正式核验要等预测和主线评分均封存后再运行。

## 合成检查

在 experiments/reserve 下执行。需要 Python 3.11 以上、NumPy、SciPy。第二条检查会在单独进程载入第三轮的 CPU 计分代码，仅对临时生成的夹具作接口对照。正式独立审计不导入那些计分函数。

~~~sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B independent/test_reserve.py -v
python -B independent/check_generated_tables.py
~~~

- [六项测试](test_reserve.py)覆盖本地编号、101 个时间块、含 Nyquist 分量的双轴余弦、失败批位不影响平局、变步后的失稳时间、全失败、预算否决及文件校验。故意给错执行次序或把已失败成员标为存活，即使同步更新摘要与完成封条也会被拒绝。
- [独立进程的兼容检查](check_generated_tables.py)在前一轮静态列表的 49 项方法上逐块计算常规与保守变换量，最大相对差 \(2.71\times10^{-14}\)。另一组夹具含 5 个方法、12 个起点、13 个推进档及时间变化的谱倾斜。与主线 CPU 评分核对统计压缩包和十张表，共 19,582 个单元格，差异 0 项。
- 另保留纯幅度缩放反例。高频拟涡能比例和峰度理论上不随正幅度倍数变化，参考误差作为分母可能恰好为零，或只因浮点求和次序略大于零。本机有 18 个配对百分比在空值和 0 之间不同，原始差、胜负平、主判据和成本吻合。这个数字可能依赖数值库。正式程序对所有差异照常报错，单列参考误差绝对值不超过 \(10^{-12}\) 的百分比分母数量和示例。不能用该阈值改判胜负。
- 当不同方法的失稳数不同时，按整批矩阵乘法求时间平均会使位级平局受批宽影响。沿用[此前的复核](../../sweep/independent/REVIEW.md)，用每轨道连续的时间轴归约。合成复核中两种相同预测分别保留 12 和 10 个成员，10 条共同记录上的峰度误差全为平局。

## 正式命令

以下参数中 work 是已核验的目录元数据根目录，spool 是存放已验证成员分段的父目录，cache 指向直接包含方法名-块号.npz 文件的目录。程序不下载、重跑仿真或覆盖正式表。自动定位 reserve/locked/reserve.json 和 reserve/results/reserve，另可通过 --lock、--folder 显式指定。--pinned 可指定开封前登记的锁文件 SHA-256。

~~~sh
python -B independent/reserve_audit.py \
  --work "$work" --spool "$spool" --cache "$cache/reserve" \
  --out independent/reports/reserve.json
~~~

- [reserve_checks.py](reserve_checks.py) 核验锁、程序和预测表摘要，并在独立进程内把第 4 组追加至原[独立时间台账](../../transport/independent/audit_ledger.py)的内存索引。按标签再重建一次随机次序。重算完整批位的全部计价，核对监控记录和变步后的失败时间。额外记录重启准备时间与首块起点字节级一致数。
- [reserve_fields.py](reserve_fields.py) 只通过 [source](../source/README.md) 已验证的离线迭代器读原始成员。逐轨核对源摘要和初值指纹，以[双向复频率](../../sweep/independent/sweep_fields.py)进行独立投影。速度、涡量及其梯度、高频涡量均逆变换到物理网格，直接重算动能、拟涡能、拟涡能耗散对应的梯度二次量、高频比例、峰度和峰值。另以频域总量检验 Parseval 一致性。逐个核验预测块，展开首档复谱并从物理场重算涡量相对误差、速度相对误差、涡量相关。
- [reserve_audit.py](reserve_audit.py) 先独立还原全部指标、[成对比较和时钟分段抽样](../../sweep/independent/sweep_scores.py)，用[直接索引重抽样](../../transport/independent/audit_stats.py)复算决策，最后打开正式统计与成绩。核对 reference、scores、means、pooled、bands、survival、pairs、cost、decision、frontier。reference 的轨号和原始数组 SHA-256 严格比对，主线内部两种变换的最大差仅要求有限且非负。输出记录独立物理量偏差、首档偏差、每种方法的稳定性与三预算、主候选对所有对手的配对和联合判据。出现表项差异返回非零并保留示例，封条或结构错误直接中止。

后续预测块只有归约结果和监测数据。程序能核对其摘要、连续性和物理约束，不能恢复未归档的中间场、独立计量当时的 GPU 时长或确认每个内部时间步的实际失稳条件。起点碰撞检查限该成员内部，跨先前数据集的查重由来源流程负责。离线标定摊销不在三项部署预算内。
