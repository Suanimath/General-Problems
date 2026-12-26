# Companions 双网络独立复算

本入口复核 [218035d 登记](../REGISTER.md)及 [6729e5b 额外变换规则](../OVERHEAD.md)。沿用 [LI50 的独立审计](../../li50/independent/PLAN.md)、[Cascade 的开发核验](../../cascade/independent/certify.py)和 [Match 的观测核验](../../match/independent/match_fields.py)。只从 [固定清单](reviewed.sha256)及其下游独立脚本抽取函数，先核哈希再局部替换单模型分支，不改上游函数或进程全局绑定。原始压缩成员沿用已核验的 [blind](../../cascade/blind/) 离线接口。不执行参赛求解器，不加载 JAX 或 CUDA。

## 用法

从 `experiments/companions` 运行。`--folder` 和 `--starts` 指向各自含 `complete.json` 和 `starts.json` 的目录，`--cache` 和 `--spool` 对应部署命令的缓存父目录和 300–349 号 ZIP 成员的缓存父目录。三个 SHA 应来自预先保存的锁。本组锁、LI50 锁、Cascade 锁依次传给 `--pinned`、`--parent`、`--cascade`。

```bash
work=/tmp/gp-cfd.0hloznch
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
(cd reaudit && sha256sum -c audit.sha256)
taskset -c 0 nice -n 15 "$work/env/bin/python" -B reaudit/test_audit.py -v
```

正式组预报封存和原评分都结束后，保留部署缓存、两个 `auxlearn` 数值权重文件、上游开发归档、验证记录与压缩成员，再执行

```bash
taskset -c 0 nice -n 15 "$work/env/bin/python" -B reaudit/audit.py \
  --work "$work" --spool "$spool" --starts "$starts" --cache "$companions_cache" \
  --folder "$companions_results/next50" --pinned "$companions_sha" \
  --parent "$li50_sha" --cascade "$cascade_sha" --out reaudit/report.json
```

[自测](test_audit.py)只生成临时合成场、虚构计时、模拟预检与数值字节。完整尺寸检查 459 个时钟和 450 项终态。缩短的 4 轨 × 80 档样本覆盖两种原生失败、百倍超限先触发、一个网络无成功者、两代快照、50,000 次重采样。另测九法全失败的统计退化情形和全部成功时的命令行序列化。命令行自测替换真实上游审批与压缩流，正式评分表比较用合成表回读。自测通过不代表真实档案已验收。

## 复核范围

1. [来源](provenance.py)先检查三锁、`complete.json`、16 张计分表齐备、统计和面速度摘要 SHA。再复查登记、训练起点、124 法选择、45 法及 LI50 子集、本次九法及硬件环境。检查两个公开模型整件 SHA、逐层形状和张量 SHA、原生步长与训练步号。仅按固定偏移读取数值，无反序列化。核对合成单步 CPU/GPU 预检收据、连续推进、重启和诊断开关的短时成本比，不重复跑模型。只重算本批内部重复，跨批重复沿用起点收据。
2. [账本](invoice.py)按种子 2026122712 加块号重建全部 51 块随机次序，核对初始化、切换、恢复收据及门控次数。谱方法核计启动和一维变换，学习模型即使失效也累计 \(s(t)=\lceil285t/2\rceil\) 步。全段 71,108 步，每轨 LC 下界 \(6s(499)+2(499+1)=427648\) 次 64² 实变换，EPD 为 1000 次。批步中一人或多人触发的额外核验均另收 \(2\times50\) 次，折算到 96²。核对逐轨高值步数、逐块并集计数和额外费用。卷积分别为每步 764,411,904 和 2,240,806,912 次名义乘加，均不折抵实变换。正式判断使用原登记下界，`budget_sensitivity` 另列增收额外检查的结果。
3. [复算](signals.py)核所有 25,000 张原始参考、LC 和 EPD 各 24,950 张原始半谱及报送哈希，两次保留的网络状态从面速度核回旋度、散度及均值。每档用归一化旋度算子的单模范数 \(d_k\) 检验 Parseval 必要条件
   \[
      |\langle u\rangle|^2+|\langle v\rangle|^2+
      \sum_{k\ne0}|W_k/d_k|^2\le V=\langle u^2+v^2\rangle .
   \]
   取遍可见正负整数模有 \(\max d_k\simeq12.428\)。非零模必有共轭伴随，所以仅靠有限速度触发 \(10^4\) 谱峰时，应有 \(V_{\max}(\max d_k)^2\ge2\times10^8\)，留 FP32 余量。奇数档取两邻步面均值，平方范数受两端最大值控制，各档使用的原生步互不重叠。由此还可核对需要额外检查的最低次数。对原生失败和观测超限分别记录首步，再按较早者删失；速度诊断只统计烧入后且首失效前各档。
4. [计分](audit.py)重做 99–499 的 401 档、100–498 的 200 个偶数档，按 1–32 壳给出共同完成者精度。复算 72 对有向比较、216 个偶数档配对指标、56 项标定分摊、失败率及精确双侧检验、整轨 50,000 次重采样、分段计时重采样与预算前沿。先完成复算再比对 `statistics.npz` 和全部 16 张 CSV。保留实空间及正负频率结果和规定半谱求和次序差异，计分浮点容差 `rtol=5e-11`、`atol=1e-12`。

## 如何解释

`status=ok` 仅说明归档一致。`formal` 分别给出 ladder 对 LC 和 EPD 的三预算、共同完成者精度、稳定性与联合结论。候选零失败且存在共同完成者、改善的配对 97.5% 区间下界大于零，才记精度通过。稳定性另需对手有失败且双侧 \(p<0.025\)。联合还需三预算都不超支。没有共同完成者不比较精度，零对零不宣称稳定性改善。表不符为 `mismatch`，改变求和次序后主结论翻转为 `sensitive`，均非零退出。破损锁、结构或物理检查不符直接中止。

`needs_native_review` 单列原生失败。一般时刻没有归档每步两分量面速度，无法逆推奇数档的两个端点、精确重放原生失败或独立恢复所有散度。谱方法完整场只核首档和留存恢复点，其余核密封摘要和物理约束。旧恢复槽无独立留存 SHA，按状态与对应块交叉验证。时钟按留存数字复算，无法重测过去的硬件时间。`cold_primary` 列一次标定、编译和留存重启费用，不含未知的原网络训练费。
