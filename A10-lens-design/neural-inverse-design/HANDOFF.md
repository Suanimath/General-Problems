# 接手说明

**2026-12-27 · 已暂停**　按用户要求暂停，未启动后续计算。20260416 的正式 GPU 原版保存在[恢复点](research/descriptor/data/GSTOP/README.md)，已支付 2,581,900 次搜索。恢复只能使用同卡及原输入日志。CPU 文件另存。 见[GPU 研究快照](GPU-2026-12-26.md)。

**2026-12-26 新指令**　用户已要求作者复现和联合优化都在同一 GPU、同一精度及预算上运行。先读[双高斯 GPU 研究记录](GPU-2026-12-26.md)和[当前实测](research/descriptor/gpu_findings.md)。历史 CPU 进度已封存。下文早期暂停指令只作历史。

**2026-12-25 停止点**　所有本轮计算会话已关闭。先读[2026-12-25 研究进度与结果](PROGRESS-2026-12-25.md)与 [DG 审计](research/descriptor/STATUS.md)。旧计划保留作历史，等待明确恢复指令。数据截至 00f07bb。核对汇总只需在 research/descriptor 中执行 `python summarize.py`，无需启动追迹。

**2026-12-25 首读**　用户已将主线调整为离散结构和玻璃与连续曲率、厚度、间距的联合优化。暂停 GPU。J00–J05 的目录核验、原评分复现、无效候选和低阶耦合实验见 [联合设计记录](research/joint_design/STATUS.md)。三色检查揭示单波长过拟合，下一步将同预算比较实际目录的整组选择和局部替换。后文保留旧阶段。

**2026-12-25 新指令优先**　暂停 GPU 实验。先读 [T01–T08 理论结果](research/theory/THEORY.md)。后续优先分析切锥边界、间距方向的近似下界和非光滑可见性。以下旧 GPU 计划留作历史，暂不执行。


先读 RESEARCH_STATUS.md、EXPERIMENT_LOG.md、NEGATIVE_RESULTS.md、NEXT_STEPS.md 与 research/README.md。协议和原始数据分别在 research/PROTOCOL.md、research/results。项目起始提交 57e700d。先核对本地 Git 日志，未推送时保留本地提交。若仅有 Git bundle，可在新目录 git clone 该完整包。远端为 https://github.com/Suanimath/General-Problems.git ，先检查远端变化，仅作普通非强制推送。

所有本轮启动的计算已结束。恢复短试与连续短试相同，不能把三步当完整实验。长期优化未启动，无需寻找后台任务。pickle 仅保留本机，不可从不可信来源反序列化。实机为原生 Ubuntu，非原交接预期的 Windows 主机。G01 只验证了小型计算和前向目标，其他作业仍使用显卡。CPU 可从 research 下的已归档面表直接复算。

2026-12-25　新增 research/cooke，冻结 C00 的公开算例，C01–C02 对独立引擎和内部簇做交叉检验。见该目录 PROTOCOL.md。暂停 GPU 的约束保持。

2026-12-25　首读 research/cooke/THEORY.md 的最少光线定理和 PROTOCOL.md 的证据边界。C08 为独立 Optiland 版本，不能误混两套库。无 GPU 作业。

C11 与 C12 全部运行结束。冻结方案见 research/cooke/HELD_OUT.md，统计见 data/C11/statistics/summary.json。不要在该组后验调参后继续作确认性声明。C12 的真实光阑口径检查见 PHYSICAL.md。

2026-12-25 · 最新推进至 C18。按用户要求理论优先，暂停 GPU。先读 [物理折中](research/cooke/FRONTIER.md) 与 [连续证明](research/cooke/CONTINUOUS.md)。主数据在 research/cooke/data，两个 4096 规格测试分别为 C11 和 C14，不能作为新方法的未见测试。光阑证明为公开三片算例上的单对处方，仅三谱线理想几何光学。

