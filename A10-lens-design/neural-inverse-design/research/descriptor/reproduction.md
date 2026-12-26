# LD 系列　公开算法复现账本

## 选择与证据

以有可执行代码、同一光学规格、同时选择目录玻璃和几何、可复算相同标量为准。当前选择 Antonov 等的 [CameraLensSimulation 公开实现](https://github.com/AntKirill/CameraLensSimulation/tree/9cf0d2594c870baa43856a856d46bbc146c2ce12)。该选择适用于此双高斯任务，不能外推为整个镜头设计领域的排名。GlassExpert 3e 和 RESTORE 各有其他规格与评分，相关历史结果留在相应研究目录。

|来源|可以核对的内容|不可直接比较之处|
|---|---|---|
|[2026 年 1 月预印本](https://arxiv.org/html/2601.22075v1)，`4.2–4.3`|95.5 mm，内层 HV-EA/CMSA-ES，λ=50、μ=5、α=1，每次 7500 万次搜索。报告最佳搜索约 0.0007，另做后处理约 0.0003，局部优化参考约 0.00007|焦距、内层算法、预算及后处理资格均有变化。见 [DG 审计](STATUS.md)|
|[PPSN XIX 正式版](https://link.springer.com/chapter/10.1007/978-3-032-36229-2_25)，LNCS 16988，第 407–423 页|摘要报告五次运行共 403 份设计优于局部优化的参照|未核实对应的参照全精度值、正式版最佳 F、任务参数和逐份结果文件。[莱顿大学记录](https://scholarlypublications.universiteitleiden.nl/handle/1887/5006277) 标注出版商版本封存至 2027-02-26。当前不能给出相对正式版最优分的数值差距|
|[作者 10 月实现说明](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/README.md#ldg-ea-implementation)、[启动参数](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/examples/ldg-ea-application/run_lens_ldgea_parallel.bash#L8-L53)、[种子](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/examples/ldg-ea-application/run_lens_ldgea_batch.py#L162-L165)|可执行 LDG-EA，99.5 mm，BIPOP-CMA-ES，末端逐任务 L-BFGS-B，20260415 至 20260419，每次 2500 万次|固定版本中未见这五次官方原始成绩或处方，故用实跑结果建立同机基准，附上与公开样例的差距|

同规格的 **F 越小越好**。参考点分开列出。默认近轴像面的模板 F=0.0005585385935856335，文件给定像面 F=0.00007278428676368485。原始模板的两个平面超出搜索允许的半径范围。补充的本地参考是 DG15 对两个平面分别取 ±1000 mm 共四种组合，再逐一使用作者 50 次梯度上限后处理所得最小 F=0.00007274623520824257。这个阈值是本地定义，无法确认与 403 的定义一致。重复玻璃按 120 个编号计与按 107 种三色折射率计也可能不同。

## 原版方法及预算

[结构和训练网格](STATUS.md)不改。十个半径的符号和六片玻璃共 16 个独立分类坐标，第一半径为正。每代先按分布抽 25 个任务，最多抽 1000 次去重，必要时均匀补足。然后按顺序抽内层种子。BIPOP-CMA-ES 对固定描述符的 10 个半径绝对值和 8 个厚度或空气隙优化，物面在无限远，光阑两侧间隔固定，像面由近轴解给出。每个任务最多 100000 次，最多 9 次大种群重启，初始步长按作者默认。看实耗而非强制停止在第 250 个候选。显式后处理固定符号、全部玻璃和全部八个间隔，仅动十个半径和像距。每代用后处理 F 选 μ=1，按 α=0.741148625264 更新，包括概率下限。跨代相同描述符只保留后处理最优。搜索期最优从全部任务的 BIPOP 记录恢复。

[worker_main.py](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/lensgopt/optimization/ldg_ea/worker_main.py#L407-L540) 与 [parsed_lens_objective.py](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/lensgopt/optimization/objectives/parsed_lens_objective.py#L386-L401) 的调用计数与 DG15 的 Python 函数级记录相符。若搜索调用为 $N$，任务数 $D$，做后处理的任务数 $P$，后处理梯度总数 $G$，则显式普通标量调用数在

$$1+N+D+3P+2G\quad \text{至}\quad 1+N+D+4P+2G$$

之间。包括初始化一次模板、每任务搜索出口、切换像面、后处理进出口与每次梯度回调的两次标量计算，另有可选终点复算。该式不把梯度内部的前向传播重复算作额外标量。每个完整包以 6390 成像和主光线加 6 条辅助光线记有效计算，另示 JAX 掩码矩形布局 8664 个位置。光学路径实际耗时还受提前失败、编译和并发影响。使用监督进程的整棵子进程 CPU 与墙钟，避免拿每代最慢单任务的时间近似多批次总耗时。独立复核和训练分账。

## 安装核对及可复算示例

|记录|内容|核查结果|
|---|---|---|
|LD00s|作者安装测试，4 次评价，不精修|正常退出，原分重放差 0|
|LD00p|λ=2，2 代，每任务 2048 次，作者默认后处理|8192 次，159 次梯度。第一代末 0.0692998301，第二代末 0.0384579380，8 份前后处方重放差均为 0|
|LD00r、LD00v|分别单、双进程复用同一 LD00p 已完成任务|输入和输出摘要相符，两次 `history.csv` 与原件逐字节一致。未重新求解，不能计作两个种子|
|LD01|[DE 示例单元 9](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/examples/double-gauss-de-example.ipynb)，种子 42，100 代，种群因子 10，workers=1，整数玻璃，不 polish|24240 次，F=0.11180707939733349，减公开小数 0.11180708 为 −6.03×10⁻¹⁰，八位小数一致。模板八位小数 0.00055854 也一致。独立固定面最坏场三色 RMS 476.36 µm|

## 运行

Linux，Python 3.12.3，公开仓库干净检出到环境变量 `LDG` 的绝对目录。`LDGPY` 是装有该仓库 `requirements.txt` 十项固定依赖、CPU jaxlib 0.6.1、SciPy 1.18.1 和 psutil 7.2.2 的解释器。监督、清洗和统计使用另一 Python，NumPy 2.3.4、SciPy 1.17.1、psutil 7.2.2。执行位置是本文件所在的 `descriptor`。`RUN` 指向自己创建的可写目录。`taskset` 所选核按实际可用 CPU 修改。保留每代样本数，降低并发以适应个人机器。作者 Bash 包装器要求 workers=λ，因此调用同一 Python 单次入口。首个种子直接用 `exec_ldg.py` 包装该入口。`ldg_cli.py` 封装相同参数、版本检查与可选恢复。

```bash
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../cooke:$LDG"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1"
python ldg_cli.py "$RUN/smoke" --mode smoke
python ldg_cli.py "$RUN/pair" --mode pair
python ldg_cli.py "$RUN/reuse" --mode pair --prior "$RUN/pair" --workers 2
taskset -c 20 "$LDGPY" de_reference.py
taskset -c 10,13,16,19,22 nice -n 18 ionice -c 3 python ldg_cli.py \
   "$RUN/full20260415" --mode full --seed 20260415 --workers 5 --cache "$RUN/jcache"
python record_ldg.py "$RUN/full20260415" LD02a
taskset -c 20 "$LDGPY" author.py replay data/LD02a/candidates.json
python check_ldg.py LD02a
```

归档文件已存在时，复跑请先在副本内指定新输出组。`de_reference.py` 对已有值带逐项验输入，在全新运行时把副本中原有 `data/LD01` 移到旁边。作者所有搜索输出都需新路径。`STOP` 放在本目录或单次输出目录，监督器终止自己的进程组。每 2 秒采样，≥90 °C 一次、≥82 °C 两次、内存余量 <4 GiB 或可用空间 <5 GiB 会暂停，降到 ≤76 °C、可用内存 >5 GiB、磁盘 >6 GiB 再恢复。意外中断时用同一设置和新目录，加 `--prior 原目录`，仅在输入 SHA-256 与任务编号完全相等时复用完整结果。中断的单个任务从其种子重算。恢复耗时要累计旧进程。`check_ldg.py` 独立重建概率、采样、任务种子、实际预算、KL、幸存者与汇总，不调用上游优化器。


## LD02a　共同第一代与异常核验

`ldg_split.py` 单独导出第一代供改进分支读取。20260415 的首代实际 25 个任务、250 万次 BIPOP、810 次后处理梯度，搜索最低 F=0.00006871113983633802，精修最低 F=0.00006869861151232488（任务 19）。50 个搜索及后处理输出逐个送回作者评分器，最大差为 0。21 场加密后，25 个后处理输出有 16 个满足同组等外径模型正间隙。此处只是开发种子第一代检查。

单独记录了任务 30 的负像距反例 `data/LD02a/conversion_30.json`。搜索模式在顶点数组外给出近轴像距，精修模式把像面追加为最后一个顶点。[轴向厚度函数](https://github.com/AntKirill/CameraLensSimulation/blob/9cf0d2594c870baa43856a856d46bbc146c2ce12/lensgopt/optics/optics.py#L902-L926) 因此对自由像面多一项 $\min(0,d_s-0.1)^2$。当 $d_s=-16.0566742874$ mm 时，该项为 261.0381240302。官方重放的其余各项之差均小于 $10^{-12}$。原分从 13918.240978 转换为 14179.279102，精修后为 14179.254585。已把本地读取器的单调性检查改为与**同一像面模式的初值**比较。不改原程序，不删异常任务。

另见 [独立点像和瞄准检查](psf_audit.md)、[前后组配对数学与检验](half_theory.md) 和 [留出协议](ldg_protocol.md)。这些开发诊断均不计作新的全局优化成绩。


## 2026-12-26 追加的横向筛选

再次查找 [LDG-EA 官方代码](https://github.com/AntKirill/CameraLensSimulation#ldg-ea-implementation) 所述五个种子的结果文件和正式版配套数据。作者文档给出了运行后如何找到 `archive.csv` 和 `summary.csv`，本轮仍未找到可用于直接逐个核对的外部实测表。因此本地运行核对对象为作者实际的代码、任务参数、随机种子、评分公式、示例分和内部预算一致性。没有用预印本约数外推 99.5 mm 的优劣。

[HyperLens 原文](https://arxiv.org/html/2612.13732v1)补充材料 S9 及表 19 明确讨论了搜索时相对孔径约束开关对最终 RMS 及多样性的影响。主存档容许在搜索中改变光圈，再按接近 f/4 的条件筛选。它提供了一个与本轮有关的反例，同一个算法可以通过口径变化获得更小的光斑。因此 GPU 配对必须记录和复核 33.33 mm 的入瞳，实际焦距也要连同误差项一起公开。不能直接按两个任务的 µm 数字跨规格排名。

