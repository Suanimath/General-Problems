# 三题的真实玻璃提名与成像对照

[调度](series.py) · [材料提名](prior.py) · [双网格比较](evidence.py) · [上游文件版本](upstream.json)

本轮的实验条件是数值工作只在本机 CUDA 设备执行。主机只负责读取文件、搬运张量、启动 CUDA、记录结果和监控资源。原版比赛评估器需要在 CPU 做数值计算，本轮不调用它。任何生成的 JSON 都需要在另行许可后用原版评分器核验，比赛由用户提交。

## 引入范围

* [HappyLens](https://github.com/WenguanZhang/HappyLens/tree/a57cd5e75290aa77404c71fde278848bd7fd047e) 的 [utils.py](vendor/HappyLens/lens/utils.py) 提供 `nv_to_g1_g2` 和 `fit_get_mat_id`。运行时只取这两个原函数的语法树，避开模块导入时的 SciPy 目录拟合。用 CUDA FP64 对每题可用目录做 Box–Cox 极大似然搜索，依作者方法按均值与全距缩放。每一批和两个原始匹配函数核对，M 距离用协方差矩阵本身。上游整套镜头生成器与优化器没有运行。保留 [Apache 2.0 许可](vendor/HappyLens/LICENSE) 和 [声明](vendor/HappyLens/NOTICE)。示例源码扩展名附加 `.reference`，避免被仓库测试收集。
* [AbbeFlow](https://github.com/HarrisonKramer/AbbeFlow/tree/323c5cd69dc14b9e0cfc42bf41639fb865c803d8) 使用 [v1 权重](vendor/AbbeFlow/abbeflow/pretrained/abbeflow_v1.pt)、[Buchdahl 升维](vendor/AbbeFlow/abbeflow/lift.py) 和[神经样条流](vendor/AbbeFlow/abbeflow/flow.py)。按张量安全模式直接加载到 GPU，检查系数约定和严格匹配的参数名。先按原生 FP32 编码，再把该组权重和系数提升到 FP64，核对编解码往返和两种精度差异。升维不能恢复缺失的实测三线色散。玻璃目录和重追迹始终使用实测 F、d、C 数据。保留 [MIT 许可](vendor/AbbeFlow/LICENSE)。

两套工具只用于预测值得试的材料。没有进行全流程论文复现、重新训练或修改比赛判分。每个上游文件的 Git blob 已按 [清单](upstream.json) 核对。

## 实验设计

对每个查询和每类距离，以第 32 个近邻的平方距离作尺度，取 log1p。混合排序包含 HappyLens 的 M 与 E 项平均值、AbbeFlow 潜空间距离和对照距离，权重为 0.44、0.35、0.21，另加最多 0.08 的低密度惩罚、0.16 的实测部分色散项，广角另加 0.10 的体吸收项。先验权重均为预设的搜索参数。对照按原物理距离排序。两组共用同一批输入和预处理，分别向相同的物理优化器提供同等大小的候选域。统计阶段耗时和设备上实际产生的记录，失败候选保留。配平候选、批次和迭代上限无法保证相同的实际光线数或耗时。

1. **先跑第二题**。[w6h7](../Optiland-WideAngle/w6h7.py) 从 w6blank2 出发，另用 zP1、Ch8、vH7 的材料坐标引导搜索。固定影响光瞳振幅的 E1、E3、E8，在 E2、E4、E5、E6、E7 每处交替提取 20 个候选，允许保留原片，强制联合替换至少两片。对照距使用 waBuild 的材料距离。若混合名单在半径内不足，用同一对照名单补齐并记录补位数。使用现有拉格朗日 Schur 补、图搜索、活动约束修正与有限光线筛选。每组最多 5 个配对候选进入几何重优化。保留初筛前三名，其余名额优先选与每个已选组合至少有两个片位不同的方案。两组的优胜者分别接受 256/512 双网格伴随优化、独立直接自相关、cuFFT、JSON 反读、加密畸变及口径检查。连续处方仅用于提名。历史参考为 [w6blank2](../Optiland-WideAngle/models/w6blank2.optiland.json)。
2. [第一题](../Optiland-RMS/round3/r6h7.py) 以 f4n5 为锚点。对照距使用 r6lag 的三色材料距离。每片各 18 个替代与原片，至少三片联合替换。两个分支用同一原始像差权重、活跃约束和图搜索预算。各取 8 组，经四段约束延续和几何优化后各复核 4 行。
3. [第三题](../Optiland-Doublet/d6h7.py) 从 d5_bestApex、d5_bphUpper、d5_bestSixAll、d5_bestStrip 分别展开，涵盖 BPH5 与 D-ZPK1A-25、N-KZFS11 与 FCD505 等组合。对照距使用折射率与阿贝数。每个位置选 36 个替代与原片，保留一半名额给两片共同替换。使用 F、C 矩阵误差筛选，按完整 d 线 ABCD 矩阵反解几何初值，再用三色共像面追迹优化。每个起点每组取 12 对。保留部分阶段检查点，最终短名单的同一处方可能出现多次。

第一、三题的独立重追采用 16×64、32×128 光瞳。每题用同一次作业重新追迹参考处方，筛掉未通过两套检查的行，按第一网格选择并且分别给出两个网格的差值。判断能否稳定改善要同时查看这两个差值、合格状态和机械余量。三道题分数都越低越好。

## 执行与记录

GPUQ `2280` 已加载模型，似然网格在边界处被保护性检查拒绝，未生成玻璃候选。保留原记录 `w6h7prior1.json`。改用中心化对数和似然导数二分后，GPUQ `2285` 加载权重，随后受其他负载影响挂起，剩余主存降至 2.50 GiB 时由保护程序终止。已保留两个 CSV 日志。GPUQ `2289` 增加 8 秒稳定窗口，启动前检查整卡负载及主存余量，原有保护全部保留。在可用内存、温度和整卡负载达到要求后，守护程序先启动 Torch，再在同一个作业中切换到 CuPy，三个问题顺序运行。请求 1 GiB 主机内存配额、2 GiB 显存、20% SM 上限，CUDA 批次间按 8% 目标占空比节流。主机核心只用于驱动和监控。未使用云端。查询状态可用 `gpuq status 2289` 和 `gpuq logs 2289`。

以下为运行时生成的路径，排队期间文件尚不存在。

* 提名与模型检查写入 `Optiland-WideAngle/runs/w6h7prior3.json`。
* 作业分阶段记录和对照汇总写入 `Optiland-WideAngle/runs/w6h7j2289.ledger.json`。检查各阶段状态、independent、no_seed 及 audit_errors 字段。独立检查失败或无候选都不能算作有效提升。
* 广角候选反读报告位于 `Optiland-WideAngle/runs/w6h7j2289*.disk.json`，边缘复核位于 `*.edge.json`。仅在通过初次独立检查后才导出到 models，仍需看后续反读、边缘复核及官方验收。
* 另外两题各自的记录位于 `Optiland-RMS/round3/runs/r6h7j2289.json` 和 `Optiland-Doublet/runs/d6gpu_h7j2289.json`。
