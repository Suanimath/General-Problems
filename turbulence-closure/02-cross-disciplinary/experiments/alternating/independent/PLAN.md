# 交替求积的独立复核

按 [正式登记](../REGISTER.md) 和 [开发规则](../TUNE.md) 审查。固定版本为 `c1d9aa763cac8037046cb2330cc3dd5c088890da`。[摘要清单](sources.sha256) 覆盖最初声明、前两轮清单、开发和求解源文件。最终方案还须提供**事先另存的正式清单 SHA-256**。运行环境为 Python 3.12、NumPy、SciPy。下列命令在 `experiments/alternating` 运行。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export work=/tmp/gp-cfd.0hloznch
taskset -c 0 nice -n 15 "$work/env/bin/python" -B independent/selftest.py
# 下面一条只在正式预测和计分均已封存且获准后运行
taskset -c 0 nice -n 15 "$work/env/bin/python" -B independent/audit_color.py \
  --work "$work" --spool "$spool" --cache "$cache/reserve" --starts "$starts" \
  --pinned "$pinned" --out independent/report.json
```

`spool` 是原 ZIP 分段目录，`cache/reserve` 存放逐块 NPZ，`starts` 存放最初 `reserve` 的 `starts.json` 与 `input.npy`。默认从本轮 `locked/reserve.json` 和 `results/reserve` 复核。脚本在源文件、清单、封存或账本不合时中止。计分表差异为 `mismatch`，累加顺序影响主裁决为 `sensitive`，均退出非零。`ok` 表示证据相符，方法胜负须另看登记判据。

1. [selection.py](selection.py) 重建 49 组、196 行设备门槛，核对未加倍步数且无保护的压力点的三次失败，依靠数组摘要对齐早期开发输入。开发清单未单独锁定数据切窗脚本 `sweep_dev.py`。重新打乱 91 项，核对失败数、成功窗口与保护请求。八段分别直接删一，再按登记浮点顺序复算损失，从资格、容差集合和成本次序重建全局及组内选择、回退与 34 项正式配置。只可检查已保存的窗口误差与摘要，无法恢复未存的开发全场或重新执行 GPU 校验。
2. [counts.py](counts.py) 独立计数。每一段启动 `b=4 ceil((s−1)/4)` 步，每步四阶段。单相计四张实变换乘瓦片数，棋盘有两片，按 `(M/96)² log(M)/log(96)` 计费。交替仅启动双相，平均全程双相，固定全程单相。外带每次刷新另收两张 96² 加四条一维复变换，高价按四张。交替组只在第 0、6 档重新启动积分。另从已固定的本地主机代码抽取调用语句，空操作遍历各类块，检查相位顺序与变换次数。该检查不执行 GPU，也无法独立实测时钟。
3. [audit_color.py](audit_color.py) 只复用 [deviator](../../deviator/independent/) 和 [reserve](../../reserve/independent/) 的独立审核、离线 ZIP 读取接口，不导入主实验。逐块核对 101×34 个时钟、摘要、变换量及首失效步，全局与分组各取自己的容差集合，即便求积相同也可能选中不同设置。重复标签在配置相同时要求包括 `forecast`、`reduced` 在内的非计时记录一致。逐轨由原始 256² 参考重建 64² 初值、整轨全谱和物理空间统计，另算半谱顺序。从逐块统计重建成功掩码、99–499 梯形积分和 50,000 次按轨配对区间，再与计分表对照。第一档可从预测场重验，其余档只有逐壳统计、矩、监测与摘要，无法从摘要反推完整场或逐子步峰值。
4. `vector` 单列严格三项降本及全 30 对区间下端大于零的 95% 精度判据。`both_registered_pass` 仅指 NGM6、JH 两个原登记联合检验。`identical_runs` 保留重复测时比，绝不合并为更多样本。`cold_color_over_vector` 为双方各加设置和原校准的比值。新筛选成本与共享编译另列于 `provenance`，未摊入单次部署。共享卡的时间起伏及同批起点被多轮使用均限制结论。
