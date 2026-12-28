# 复现说明

## 环境

- 官方评测路径使用 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0)，引擎固定为 Optiland `61f096bbf038b29a19681aabda5a061bf839b40c`。硬件评测口径由主办方指定，为 NumPy CPU。使用其 `requirements-lock.txt` 与 Python 3.12。报告内 `engine.mismatch` 应为空。评测器自带的示例实测记录保存在 `models/base.report.json`。
- GPU 搜索使用 NVIDIA RTX PRO 4500 Blackwell，CuPy 13.6，CUDA FP64。候选玻璃取自同一套固定目录。搜索阶段跟随低占用率限制，`guard.py` 把各题的 CUDA 进程串行化，`duty.py` 在工作批次中插入同步和休息。通过 `RMS_CORE` 指定一枚允许的核心，默认使用复现实验中的逻辑核心 22。
- 标准验证只需要评测器及其锁定依赖。若无 NVIDIA GPU，可以在已安装评测器的目录中直接运行下方 Python 命令。独立复核另需安装 C++17 编译器，代码使用 Linux 动态库。
- `base.json` 来自评测器的 `examples/wide_angle.json`，`LICENSE`、`OPTILAND_LICENSE.txt` 是配套许可。玻璃索引表与初始 CUDA 追迹器沿用同一工作区的 Optiland RMS 实现。中间 `.npz` 的玻璃编号取 `glass.json` 的键顺序。独立交付的镜头 JSON 只依赖官方目录和评测器。

## 只验证镜头

假设当前目录为本项目。将变量设置为本地实际路径，`KEY` 设为候选的短文件名。标准入口是主办方未修改的 `challenge_evaluator.py`。

```bash
export RELEASE=/absolute/path/to/challenges-eval
export PYTHONPATH="$RELEASE${PYTHONPATH:+:$PYTHONPATH}"
export CPU_PYTHON=/absolute/path/to/judge-env/bin/python
export GPU_PYTHON=/absolute/path/to/cupy-env/bin/python
export KEY=ring3

"$CPU_PYTHON" "$RELEASE/challenge_evaluator.py" "models/$KEY.optiland.json" \
  --challenge wide_angle --output "runs/recheck_$KEY.json"
```

在本机带热保护的命令如下。

```bash
./run.sh check "$KEY"
./run.sh audit "$KEY"
./run.sh cpu "ray_audit_$KEY" beam_audit.py "$KEY"
python3 layout.py "$KEY"
./run.sh cpu "sensitivity_$KEY" tolerance.py "$KEY" 96
```

`audit.py` 读取已保存的 `models/$KEY.report.json` 中评测器重建的实际面形，并验证与内部参数的一致性。它独立计算 256 和 512 两个瞳面网格的复瞳自相关，再检查非计分频率。 `beam_audit.py` 重算 121 个半视场的几何成像，并参考提交文件自动生成的物理口径。该验证使用离散样本。 `tolerance.py` 分别改变单段轴向距离或单面曲率，给出敏感度筛查。改变间隔时，之后的各面与传感器整体平移，其他间隔保持固定，未额外调焦。它不代表工厂良率。

## 从公开示例重新搜索

在副本中运行以保留已经验证的设计。下列脚本每次只执行一个受保护任务。每次搜索都固定随机种子，GPU 线性代数和软件版本可能影响临界分支的排序。候选名末尾数字表示所在批次排序，从零开始。

```bash
./run.sh cpu compile release.py
./run.sh cpu base verify.py base
./run.sh gpu check gpu.py
./run.sh gpu check_band band.py
./run.sh gpu start search.py start 896 6931
./run.sh gpu e1 evolve.py start e1 896 1883 4
./run.sh cpu jade1 verify.py e1_0

SLOT=4 ./run.sh gpu slot4 search.py slot4 896 54712
SLOT=4 ./run.sh gpu flow4 glassflow.py slot4 flow4 143249
SLOT=4 ./run.sh gpu pair4 profile_catalog.py flow4_0 pair4 532 19748
./run.sh cpu pol1 polish.py pair4_0 pol1 .005 .002
./run.sh cpu judge_pol1 verify.py pol1
```

`verify.py` 构造 Optiland 原生文件，在内存中执行同版本官方评测，并将结果存为 `.report.json`。最终还可通过上面的命令行入口对冻结文件重新评分。选择时应同时检查 `eligible`、`official`、`status`、`violations` 和 `mtf_convergence`，仅以全部通过后的 `score` 为准。搜索阶段的 `proxy`、`predicted`、`c` 包含不同量纲的中间目标，不能相互直接比较。

## 畸变场间极值与平面光阑余量

在四个计分视场之外，加入 0.125° 或 0.25° 的畸变约束。完工后以独立光路在 30,001 个角度重算，并用极值搜索复核峰值。验收命令为 `./run.sh cpu "d_$KEY" distortion.py "$KEY"`。已有正式报告的空气光阑方案另可运行 `python3 mount.py "$KEY"`，检查光阑环延伸至相邻镜坯边缘时的最小轴向距离。这里对挡圈的要求高于比赛原规则。

```bash
WIDE_DSTEP=.125 WIDE_DLIMIT=.01996 WIDE_STOP=.005 WIDE_EMIN=23.5205 WIDE_FMIN=3.80015 \
  ./run.sh cpu safe1 polish.py pol1 safe1 .012 .0015
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.01 WIDE_STOP=.02 FNUM=3.805 \
  ./run.sh gpu sta stations.py pair4 sta 176 4 16 15 3 14 17 5 18
./run.sh cpu mech frontier.py stas4_0 mech
./run.sh cpu distortion distortion.py pol1 safe1 mech50 mech100 mech200
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.01 WIDE_STOP=.02 WIDE_DIST=.0189 FNUM=3.805 \
  ./run.sh gpu reserve4b profile_catalog.py stas4_0 reserve4b 352 27319
WIDE_DSTEP=.125 WIDE_DLIMIT=.019925 WIDE_STOP=.02 WIDE_EMIN=23.523 WIDE_FMIN=3.801 \
  ./run.sh cpu clear1 polish.py reserve4b_0 clear1 .05 .003
./run.sh cpu dclear1 distortion.py clear1
MALLOC_ARENA_MAX=2 ./run.sh cpu judge_clear1 verify.py clear1
```

为进一步探索玻璃组合，先用复瞳积分对由目录光学常数定义的 24 个参数求导，再按新的机械约束重复筛选。以下命令中 `WIDE_FULLSTOP=1` 表示额外要求平面挡圈可延展至相邻两片镜坯的机械半径。其他环节采用官方定义下的光阑半径。

```bash
./run.sh cpu spectral spectral.py pol1 pair4_1
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.005 WIDE_STOP=.018 WIDE_DIST=.0189 EFL=23.53 FNUM=3.803 \
  ./run.sh gpu dc1 direct_catalog.py pol1 dc1 336 2973
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.005 WIDE_STOP=.02 WIDE_DIST=.0193 EFL=23.53 FNUM=3.803 WIDE_WEIGHT=.019 \
  ./run.sh gpu dc2 profile_catalog.py clear1 dc2 272 19215
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.005 WIDE_STOP=.02 WIDE_DIST=.0193 EFL=23.53 FNUM=3.803 WIDE_FULLSTOP=1 \
  ./run.sh gpu mount1 restage.py mount1 dc2 dc1 reserve4b pair4
```

## 复瞳 GPU 筛选及平面挡圈分支

从上面的 `mount1` 检查点继续。对保留的每组玻璃，在平面挡圈约束下联合更新曲率和厚度。CUDA 程序运行双精度球面光线追迹和离散复瞳自相关，读取评分器目录中的三色吸收数据。筛选阶段取每个父代前 128 组，瞳面 128×128，分数用于排序。最终成绩由原版评测器的固定网格决定。

```bash
SLOT=4 WIDE_GAP=.05 WIDE_GUARD=.005 WIDE_STOP=.02 WIDE_DIST=.0193 EFL=23.53 FNUM=3.803 WIDE_FULLSTOP=1 \
  ./run.sh gpu mount2 profile_catalog.py mount1_0 mount2 292 291735
./run.sh cpu atten attenuation.py pol1 clear1 mount1 mount2 dc2 dc1 reserve4b
./run.sh gpu gpuchk screen.py check pol1 clear1
./run.sh gpu scan screen.py 128 mount1 mount2 dc2 dc1 reserve4b
WIDE_DSTEP=.125 WIDE_DLIMIT=.019925 WIDE_STOP=.02 WIDE_EMIN=23.523 WIDE_FMIN=3.801 WIDE_FULLSTOP=1 \
  ./run.sh cpu ring1 polish.py mount2_0 ring1 .05 .003
WIDE_DSTEP=.125 WIDE_DLIMIT=.019925 WIDE_STOP=.02 WIDE_EMIN=23.523 WIDE_FMIN=3.801 WIDE_FULLSTOP=1 \
  ./run.sh cpu ring2 polish.py mount2_1 ring2 .05 .003
WIDE_DSTEP=.125 WIDE_DLIMIT=.019935 WIDE_STOP=.02 WIDE_EMIN=23.522 WIDE_FMIN=3.8005 WIDE_FULLSTOP=1 \
  ./run.sh cpu ring3 polish.py mount2_2 ring3 .05 .003
./run.sh cpu dring3 distortion.py ring3
MALLOC_ARENA_MAX=2 ./run.sh cpu judge_ring3 verify.py ring3
```

在 `audit.py` 已生成相应的 CPU 复算记录后用 `./run.sh gpu sweep sweep.py 256 .125 pol1 clear1 ring3` 可在 241 个角度上检查 20 lp/mm 的 MTF。该检查不会移动传感器，也不会改变计分视场。改变采样间距前需确认 0°、10°、20° 和 30° 均被采样。

保留的 `runs/sweep2.log` 最后一行为 `terminated`。该任务在打印三组结果、写完数据后触发热保护暂停，随后通过其监督进程结束。三个 CSV 均为一个标题行和 241 个角度，三份 JSON 均可解析。独立脚本 `compare.py` 会校验采样点数、从原始表重算平均损失并比较标准视场分数。量化验证使用实际输出，不以该进程的退出状态判定光学通过。镜头合法性由单独执行的官方评测器判定。

原生文件与官方示例一样，使用 `Infinity` 表示平面半径和无限远物面。请直接使用 Optiland 的读取器或官方评测器，避免通过不接受无穷值的通用 JSON 编辑器另存。

```bash
python3 prescription_csv.py "$KEY"
python3 compare.py pol1 clear1 ring3
```

`prescription_csv.py` 从官方报告导出可读的实际曲面、顶点、厚度、玻璃和机械半径。内部编号从 0 开始，最后一行给出传感器位置。CSV 只用于检查。

精算敏感变量的命令为 `./run.sh cpu gap_ring3 gap_test.py ring3 10`。零基编号 10 代表第 5 片和第 6 片之间的空气间隔。初筛表 `ring3_sensitivity.csv` 使用一基编号，同一间隔对应编号 11。初筛采用 96 瞳面网格，精算恢复 256。只估算原处方光学性能变化，不重新对偏差后的处方做全部合法性检查。

## 附加离轴对照

```bash
./run.sh cpu wing wing.py ring3 wing .912
./run.sh cpu shoulder shoulder.py ring3 wing912
```

仅用自编 256 瞳面复算。沿用 ring3 的玻璃和几何约束，同时在 26°、26.75°、27.25°、27.75°、28.5° 给切向 MTF 添加 0.912 下限。以 0.25° 步长从 25° 到 29.5° 验证，最低值从 0.907694 提高至 0.912206。四个原计分视场的估计损失由 0.003968607 增至 0.003971046，代价约 0.0615%。`wing912` 仅作为非计分方向改进与原目标权衡的实验对照，未进入官方验收。
