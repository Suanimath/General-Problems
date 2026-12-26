# Match 独立 CPU 复算

本目录只调用 Python 标准库、NumPy、SciPy 及前几轮的独立工具。无模拟、网络或 GPU 入口。开发阶段只使用 [合成夹具](test_match.py)。[审计方案](PLAN.md)与[正式协议](../REGISTER.md)另列。

## 复验

从仓库根目录执行。合成测试只在本目录创建临时文件，结束后自动清理。

```bash
cd turbulence-closure/02-cross-disciplinary/experiments/match
work=/tmp/gp-cfd.0hloznch
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 15 taskset -c 7 "$work/env/bin/python" -B independent/test_match.py -v
```

五项测试覆盖两种精度及时间网格、解析幅值缩放的谱误差、LI 原生失效和非有限峰值、先超限后失效、没有共同成功者、同轨精确平局、输入完整性与命令行。小型模拟档案用独立的实半谱乘数及物理矩产生。命令行测试用 12 个占位方案、4 条合成轨道做 50,000 次配对重采样，逐表检查含 396 条偶数档配对的文件。命令行回读检查检验序列化与比对，解析缩放、手工失败次序及已注册预算比另作数值断言。测试通过不代表任何真实工况已经复核。

组内完成预测封存与评分后，以该组名称运行。`CACHE_PARENT` 和 `RESULTS_PARENT` 与 `grade.py` 的 `--cache` 和 `--out` 相同，都指向含多个组的父目录。默认结果父目录是 `match/results`。

```bash
key=stationary
nice -n 15 taskset -c 7 "$work/env/bin/python" -B independent/audit_match.py "$key" \
    --cache "$CACHE_PARENT" --results "$RESULTS_PARENT" \
    --out "independent/report_$key.json"
```

可选组名为 `stationary`、`reserve`、`stationary64`、`reserve64`。`--pinned` 可传入预登记的组锁 SHA-256。`--previous` 可指定历史比较组的结果目录，默认按来源选 `climate/results/steady64` 或 `reserve/results/reserve`。旧组尚未完成时可用 `--defer-history` 暂缓历史比较，状态为 `history_pending`，旧组就绪后完整重跑。

## 复核和结论边界

- [台账](match_ledger.py)重建 24 个开发候选、8 个窗口的留一窗损失与带保护触发的排序，核对锁、代码和输入摘要、原始轨道状态、时钟、随机块序、切换时刻、常规及保守变换计数。开发输入与原始轨道身份按摘要核对，不重算训练流场或实际 GPU 时间。`cold_primary` 另将共享编译和全套标定计给主方法并与 LI 的 `job_s` 比较。搜索费另列，未估计外部网络预训练成本。
- [观测重建](match_fields.py)读取缓存的 `reference_inputs.npz`，包含初始和首档半谱及公共逐档谱、矩。复核两帧的物理摘要和各帧的分壳约束，并与上一轮的公共统计交叉核对。旧 `steady64` 仅存全窗谱，旧 `reserve` 还存两个半窗谱。此路径未从 256² 原始未来场重建公共投影。
- 对 LI 的所有 `li-NNN.npz`，按已封存的 complex64/128 原始半谱检查复共轭、零模和 Nyquist，重新构造提交快照与摘要指纹。恢复有符号完整频面，再按整数半径分壳。以物理场计算能量、拟涡能、涡量梯度平方、上半段拟涡能分率、峰度和峰值，同时核对谱恒等式。谱算法同样复算首档，后续档依赖各自密封的紧凑观测。未经输出的内部状态依赖原生监控器。`li_native_events` 列出需追查的 LI 原生失败，有限速度证书不足时不能据此断言某一步的谱峰越限。
- [统计](audit_match.py)先独立生成全窗、两等长半窗和偶数相对时间统计，随后才读本次发表的分数。比较 `statistics.npz` 以及 `effective`、`cost`、`scores`、`means`、`bands`、`pooled`、`survival`、`pairs`、`decision`、`frontier`、`even`、`even_pairs` 共 12 张 CSV。分数只计共同完成者，稳定性和部署成本保留完整批次。两种时间网格共享失败掩码，偶数子网格不会恢复已在奇数档失败的样本。
- `status=ok` 表示可验证的档案与统计一致。`full_vs_li.meets_joint` 单独表示本组是否通过联合判据，只有两组原生 FP32 均达到协议条件才可作联合改善主张。`mismatch` 会保留不一致示例并返回非零退出码。校验和、掩码或基本物理约束错误会立即报错。
