# 复算与重放

## 最短复核

用 CPython 3.12 的独立环境，按 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0) 的 requirements-lock.txt 安装依赖，令 RELEASE 为其本地绝对路径。官方复核不依赖本项目的编译产物或 GPU。在本目录执行以下命令，从实际镜头文件重新计算。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$RELEASE/challenge_evaluator.py" models/fixed20.optiland.json --challenge rms --output /tmp/fixed20-recheck.json
python "$RELEASE/challenge_evaluator.py" models/haf54.optiland.json --challenge rms --output /tmp/haf54-recheck.json
python card.py
```

发布标签解引用后的提交为 7edc3fcfa29b8baab002d2a647a8ab275b66bb17，Optiland 固定源码为 61f096bbf038b29a19681aabda5a061bf839b40c。评分实际使用 Python 3.12.3、NumPy 2.5.4、SciPy 1.18.1。每份报告的 engine 包含 3,889 个文件的摘要和环境检查结果。card.py 只校验和汇总已有报告。独立复算不使用四舍五入后的网页分数。

## 复现搜索及独立物理检查

以下命令会写同名文件，重跑时建议在副本中执行。Linux、g++、Python 3.12、NVIDIA 驱动和 NVML。搜索用 CuPy 13.6、NumPy 2.1.3、CUDA 12 和 RTX PRO 4500 Blackwell，FP64。评测和独立检查使用另一套前述锁定环境。令 GPU_PYTHON 与 PYTHON 分别指向这两套环境的 Python。若运行于其他机器，选用实际可用的逻辑核心，并按本机 CPU 包温度传感器检查 guard.py。运行期间的环境温度、CPU 占用、GPU 整卡功率、显存和暂停标志写入 runs 目录，含机器其他程序的影响。机器共用 GPU 排队，守护进程使用每用户一把锁。实际暂停由传感器读数触发，门限并非实测上限。占空比 0.46 是内核提交的节奏目标。

```bash
export SLOT=11 RMS_CORE=20 RMS_DUTY=.46 NVIDIA_TF32_OVERRIDE=0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p models runs
"$PYTHON" build.py
"$PYTHON" signedbuild.py
"$PYTHON" finebuild.py
"$PYTHON" reserves.py build
"$PYTHON" test_invariants.py
run_optical_batch() {
  local tag="$1"
  shift
  DEVICE_RMS=gpu "$GPU_PYTHON" guard.py "$tag" "$@" >"runs/$tag.log" 2>&1
}
run_optical_batch scan sweep3.py bassarab scan
run_optical_batch stops stops.py
run_optical_batch qt quartet.py bassarab qt 0 10 11 15 10
run_optical_batch qc quartet.py lah52 qc 1 7 8 14 7
PATH_SEED=612291 PATH_TRIALS=1880 PATH_KEEP=900 HEAT=1.1 run_optical_batch markov bridge.py markov bassarab altpairs_0 stop10 qc_0
"$PYTHON" guard.py shellseed shellseed.py
run_optical_batch shellair shellrun.py shellair 0
run_optical_batch shellcement shellrun.py shellcement 1
run_optical_batch hullroot relax3.py hullroot bassarab
run_optical_batch treeA tree3.py treeA hullroot 96 9 1380
run_optical_batch treeB treeB.py treeB hullroot 120 12 1100 hard
run_optical_batch resp response.py bassarab resp
run_optical_batch combine compose3.py resp combine 178
run_optical_batch tricolor front3.py bassarab tricolor
run_optical_batch hinge hinge3.py hinge 3600 214158
```

上轮的 bassarab、lah52、altpairs_0 等文件作为初值。stop10 在本轮 [光阑切换试验](stops.py)中生成，已存入 models。高通量搜索使用代理分数、不同光瞳网格与软约束，数组最小值不保证入选。非线性搜索的候选顺序可能受浮点库和 GPU 调度影响。两次完整源文件复测的结果更适合跨机器比较。

## 几何精修和复核

```bash
export PYTHONPATH="$RELEASE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON RELEASE SLOT=11 RMS_CORE=21
"$PYTHON" guard.py refreserve20 reserves.py models/bassarab models/reserve20 .0002 .00002 0 4.079998
RIM_SCALE=1.00003 RIM_EXTRA=.00010 "$PYTHON" guard.py reffixed20 reserves.py models/reserve20 models/fixed20 .00020 .00002 0 4.079998
"$PYTHON" guard.py refhaf54 reserves.py models/qc_0 models/haf54 .05 .002 1 4.0796
"$PYTHON" guard.py refbond10 reserves.py models/haf54 models/bond10 .01 .001 1 4.0798
for key in reserve20 fixed20 haf54 bond10
do
    bash fine.sh "$key"
done
for key in fixed20 haf54
do
    "$PYTHON" guard.py "rim$key" rim.py "$key"
    bash released_check.sh "$key"
done
"$PYTHON" guard.py stat_fixed20 stationary.py fixed20
"$PYTHON" card.py
```

released_check.sh 重新导入实际提交文件。它还调用不同的 C++ 光线实现、单参数灵敏度分析和独立于几何目标的标量 FFT。几何认证不依赖哪个 GPU 曾经生成过起点。原始设计受赛事玻璃库、三波长和离散半视场定义限制，不能作为实物成像保证。

## 拓扑、材料下界与公差复核

以下命令沿用上面的环境、run_optical_batch 函数、光谱目录、初值和已有搜索记录。保留预选和资料检查点是因为后续的去重依赖已试过的处方。sub3 需要 sub2 的记录，复现 CPU 子问题时需要 sub1 的清单。GPU 的主动等待由 duty.py 按 RMS_DUTY 设置。

~~~bash
run_optical_batch stoptrack stopmove.py stoptrack 6 9 13 17
run_optical_batch adaptive stopadaptive.py adaptive 9 6 8 4 13 17 3 10 11 12
run_optical_batch meet meet.py resp meet 28 1984
run_optical_batch block block4.py block 20 1792 132 5600
run_optical_batch sub1 exact4.py sub1 .1703 0 150000
"$PYTHON" guard.py check_four check_four.py
RMS_DUTY=.36 run_optical_batch sub2 exact4.py sub2 .1757 12 195000
RMS_DUTY=.36 run_optical_batch sub3 finish4.py sub3
bash controlled.sh same
bash controlled.sh center
run_optical_batch tol risks.py haf54 tol .1747 total
run_optical_batch expect risks.py haf54 expect .1747 expect
for key in tol expect
do
    bash fine.sh "$key"
    "$PYTHON" guard.py "phy_$key" physical_check.py "$key" >"runs/phys_$key.log"
    "$PYTHON" compare_risk.py "$key" >"runs/check$key.log"
done
"$PYTHON" guard.py ensemble_full ensemble.py haf54 tol expect fixed20
"$PYTHON" card.py
"$PYTHON" test_invariants.py -v
~~~

Bassarab、LAH52 沿用上一轮处方及原有独立检查记录。本轮新增历史基准对照时保留了这些结果。sensitivity 表中最后一组是传感器离焦，固定传感器的方差试验排除了该项。误差尺度、光瞳密度和随机种子均可在 [ensemble.py](ensemble.py) 中查看。

CPU 和 GPU 在不同环境中分别承担复核与高通量寻优。日志中的代理量、正则阈值或中途保留的光线网格均不可直接当成竞赛成绩。最终三题的重放方式见 [联合复算说明](../../Optiland-Results/REPRODUCE.md)。

## 2 nm 焦距余量试验

在已有 Fixed20、依赖和独立追迹库的同一目录执行。第一次缩放记录不读取新成绩，第二次把评测值与预测对照。若要从空目录重做，应先完成上面的历史解准备。

~~~bash
export SLOT=11 DEVICE_RMS=cpu
"$PYTHON" similarity.py fixed20 sim2 49.500002
bash fine.sh sim2
"$PYTHON" similarity.py fixed20 sim2 49.500002
RIM_SCALE=1.000003 RIM_EXTRA=.00001 "$PYTHON" guard.py reffixed2 reserves.py models/fixed20 models/fixed2 .00020 .000002 0 4.0799998
bash fine.sh fixed2
"$PYTHON" guard.py rimfixed2 rim.py fixed2
bash released_check.sh fixed2
"$PYTHON" guard.py ensemble_new ensemble.py fixed2
"$PYTHON" guard.py localfix2 stationary.py fixed2
"$PYTHON" card.py
~~~

[静态方向尺度](runs/local_fixed2.json)按有限差分估计，未给出全局最优性证明。
