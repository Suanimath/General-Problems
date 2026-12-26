# 40 × 50 追加比较的独立审计

主程序以 `0808be3acbbc2fe8c2fc318f984df4f9e0cc4fe7` 和 `6f2021cd15a5ad492184ed5948ef76fb76e8b917` 的[登记](../REGISTER.md)、[样本边界](../SPLIT.md)及[储量方程](../RADIAL.md)为准。独立 CPU 工具重用 [cascade](../../cascade/independent/PLAN.md) 的轨道、预算与计分审计。本批只作探索。主方法 `radial`，优先列 `ladder`、`jhs22`、`eki`，另列 `jhs22` 对 `eki`。检查全部 39 个主方法对比的 `registered` 与 `meets_joint` 都为假。输出 `formal_claims=0` 表明没有登记显著性判决。

## 命令

在 `experiments/feedback` 下运行。先校验工具及源码，仅用合成数据自测。将 `cpu` 设为可用的一个逻辑核。

```bash
export work=/tmp/gp-cfd.0hloznch CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
(cd .. && sha256sum -c feedback/independent/tools.sha256 && sha256sum -c feedback/independent/sources.sha256)
(cd independent && sha256sum -c audit.sha256)
nice -n 15 taskset -c "$cpu" "$work/env/bin/python" -B independent/selftest40.py -v
```

预测封存、正式评分和统计归档全部完毕后，按**事先分别留存**的 SHA-256 复算。`parent` 来自 `../cascade/locked/next50.json`，`pin` 来自 `locked/next50.json`，两者不相同。`starts` 是 `cascade` 准备的 50 个初值目录，`reserve` 是旧 30 条初值目录或其 `starts.json`。`cache` 应为本批反馈试验的 `predict --cache` 参数，工具自动追加 `next50/`。`spool` 为同一份 50 轨道原始成员的本地压缩缓存父目录。`--folder` 是本批结果目录，默认 `results/next50`。

```bash
nice -n 15 taskset -c "$cpu" "$work/env/bin/python" -B independent/audit40.py \
  --work "$work" --spool "$spool" --cache "$cache" --starts "$starts" \
  --reserve "$reserve" --pinned "$pin" --parent "$parent" \
  --folder results/next50 --out independent/report.json
```

审计不请求网络、执行 GPU 求解器或调用正式计分函数。程序先检查预测和统计是否封存。若发现缺件、来源错误、断档或伪造状态即退出。正式比对中的 `mismatch` 表示数字或表格不符。`ok` 仅表示本次复算一致。省略 `--reserve` 时若旧组缺少收据，需查看 `provenance.all_previous_checked`。

## 复核范围

- 按两份锁复原父组 124 项筛选、45 个历史配置和本轮 40 项配置，核对校准来源、设备门槛及初值查重。子组的 90 项数值门槛按实际阶段、两套合成种子中的常规输入和开发输入摘要核实。其中起步段有三个输入，常步段有两个。另查 8 条切换恢复和 2 条压力验证收据，标明是否各为预记 6 次收缩。没有从日志重新运行设备。
- 每轨 499 个输出间隔分成 101 块，两块各 3 档，随后 98 块各 5 档和最后 3 档。逐块核对种子 \(2026122611+4000+b\)、交错次序、步数、时间、交接、全批次费用、未保护分支、失败时间与掩码。对主方法及三个重点对照分别检验每条轨道的变换数 \(4[k(499+6(m-1))+18]\)，\(m\) 为前六档的步数倍数。另报原折叠和全额计费、含标定费用的 624 条部署比较，以及额外恢复初始化。
- 核对 4,040 个压缩预测块的散列。把两代检查点（块边界 100、96）重新投影至观测半谱，核实与块末摘要、监控、计时前缀及恢复收据的一致性。仅最新版保存整份状态的独立摘要。旧版能核实观测和状态形状，不能证明早期所有历史量逐位无误。若曾重复从同一块号恢复，主程序只保留该块号最后一次额外初始化表。
- 全部 50 条原始轨道从本地验证缓存逐条读取。用完整有符号复谱和直接物理矩独立重建首帧、首档及 99–499 的整窗与半窗，另用规定半谱顺序查 1 ULP 敏感的配对计数。预测缓存只保留首档场和各档统计，除两代检查点外不能据此还原其余时刻整场。核对所有统计、精确检验、50,000 次配对重采样、成功率、门槛、条件误差、三预算前沿及重复初值敏感性。费用和恢复使用同机封存台账，无法从数字签名复测耗时。
- `capacity.py` 在父组已封存的两份粗矩上独立解三对角正定系统。令 \(H\) 为含损耗的外层导纳矩阵，入口电导 \(g\)，单位驱动状态 \(v=gH^{-1}e_1\)，容量矩阵 \(B=\operatorname{diag}(j/2)\)。展开 \(Y(s)=g-g^2 e_1^T(H+sB)^{-1}e_1\)，得 \(Y=g(1-v_1)\)，\(C=v^TBv\)，二次项系数为 \(-(Bv)^TH^{-1}(Bv)\)。以各层实际损耗和计算 \(Y\)，并按 \(1/(cj^2)\) 加权求能量比。独立重建角向权重、双收支系数、有效容量和每段保护衰减率。合成检查另用实内积径向分量验证储量、相位和两笔收支，用[已独立核验的应变参考](../strain/README.md)核对 JHS 与 JHL 的系数映射。
- 轨道复算内容取自[既有审计模块](tools.sha256)，本批主代码摘要见 [sources.sha256](sources.sha256)。合成自测只提取公开的参数、变换计划与纯代数定义，拒绝读取正式资料。边界测试覆盖失效当步、换步后一小步、整组失效、错误声明、次序、时间、费用、块散列与检查点被改写。
