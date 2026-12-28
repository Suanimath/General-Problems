# 复现说明

所有相对路径均从本目录出发。建议将整个目录复制到独立工作区后复现，以便保留原始数据。网站仅需 [plane.optiland.json](models/plane.optiland.json)。其余 JSON 用作搜索状态或评测记录。

## 直接核分

参考评价器为 [optiland/challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0)，提交 `7edc3fcfa29b8baab002d2a647a8ab275b66bb17`。该版本的 requirements-lock.txt 固定了 Optiland 源码 `61f096bbf038b29a19681aabda5a061bf839b40c` 和数值依赖。实验使用 Python 3.12.3、NumPy 2.5.4、SciPy 1.18.1。环境锁核验了 3,889 个文件，`mismatch=[]`。CPU NumPy 是规则指定的正式评分后端。

在装有该版本评价器依赖的环境中设置 `E` 为评价器根目录。只需评分时不需要 CUDA、GPU、SLSQP 或本目录的 C++ 编译。

```bash
export E=/absolute/path/to/challenges-eval
export PYTHONPATH="$E:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum models/plane.optiland.json
python "$E/challenge_evaluator.py" --challenge doublet models/plane.optiland.json >runs/recheck.json
python - <<'PY'
import json
r = json.load(open("runs/recheck.json"))
assert r["official"] and r["eligible"] and not r["violations"]
print(r["score"], r["paraxial"])
PY
```

若没有已安装的环境，可按官方仓库的安装说明创建隔离的 Python 3.12 环境并安装 `$E/requirements-lock.txt`。不同的 Optiland 源码或目录散列可能使报告只给出 `unofficial_score`。原始 CLI 输出位于 [runs/plane_cli.json](runs/plane_cli.json)。

## 独立追迹与回归测试

```bash
g++ -std=c++17 -O3 -fPIC -shared model.cpp -o model.so
python tests.py
python audit.py plane nominal primary_0
python sensitivity.py plane primary_0
python contrast.py 20 128,256 plane
python contrast.py 100 128,256 plane
```

`tests.py` 读入物理处方、初值缓存和原始报告，检查官方样例、矩阵导数、光阑差异、文件哈希与评分。矢量交叉验证 `audit.py` 只需要 NumPy 和导出的评分器报告。`contrast.py` 依赖评价器。扰动分析只计算几何光斑和近轴量，未把任何扰动结果当成参赛成绩。

## 从已保存的曲面光阑处方继续

```bash
python plane.py nominal replay 1e-6
python verify.py replay
python audit.py replay
```

这会在 `models/` 中写入新的 `replay.json`、`replay.optiland.json` 和 `replay.report.json`。重优化所得末位受数值环境、编译选项和迭代终止条件影响。复核提交文件应直接使用上面的 CLI 命令。

## 离散搜索路径

GPU 批处理使用单张 NVIDIA RTX PRO 4500 Blackwell、CuPy 13.6 和 FP64 CUDA。GPU 环境与评分环境分开。本目录中的 `glass.json`、`excluded.json` 是由相同冻结目录得到的三色记录与排除项，沿用第一题的数据。搜索不接受用户自定义折射率。数据按目录顺序建立名称到整数的映射，变更顺序会改变 NPZ 索引。

下列命令保留原实验的关键路径。定义 `P` 为评分环境的 Python，`G` 为能导入 CuPy 的 Python。二者应均可导入 NumPy。P 环境另需 SciPy 和官方评价器。CUDA 路径须与本机一致。设置 `RMS_CORE` 为进程允许使用的一个 CPU 核。

```bash
export RMS_CORE=23 RMS_DUTY=.46
export P=/absolute/path/to/judge/python
export G=/absolute/path/to/cuda/python
export PYTHONPATH="$E:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_cpu_step() { DEVICE_RMS=cpu "$P" guard.py "$@"; }
run_gpu_step() { DEVICE_RMS=gpu "$G" guard.py "$@"; }
run_gpu_step first first.py 4096 1734 first
run_cpu_step firstref finish.py first firstref 12 .0001
run_cpu_step firstscore verify.py firstref_0
run_cpu_step proj project.py proj firstref_0 firstref_1 firstref_2 first_4 first_5
run_gpu_step suite fromrank.py proj suite 0 32768
run_cpu_step quick finish.py proj quick 20 .000001
run_cpu_step nominal nominal.py
run_cpu_step nomjudge verify.py nominal
run_cpu_step plane2 plane.py nominal plane 1e-6
run_cpu_step planejudge verify.py plane
```

第二条独立路径从同时消去一阶纵向和横向色差的厚双片初值开始。它用于检查其它结构与全目录条件投影，不是得到平面光阑处方的必需步骤。

```bash
run_cpu_step aseed2 achrom.py aseed 8192 350001 all pos neg left
run_gpu_step branchA branch.py aseed branchA 0 32768 62
run_cpu_step anchors representatives.py
run_cpu_step projmulti multirank.py projmulti 4096 anchor1 anchor6 anchor7 anchor46 anchor0 nominal anchor2 anchor4 anchor8 anchor9
run_gpu_step branchB branch.py projmulti branchB 0 40960 48
run_cpu_step primary center.py
run_cpu_step primaryjudge verify.py primary_0
run_cpu_step cementseed cement.py 4015 32768
```

全目录批处理使用 `atlas.py`，共六个交错分片。每个材料对从同一个几何起点转移，保留 d 线表面光焦度与约化厚度，然后进行独立非线性搜索。通过分片内预选后，才逐步增加光瞳密度和连续优化步数。每一对经过早期光线搜索并不代表每一对都通过了全密度正式评测。

```bash
for part in 0 1 2 3 4 5; do
  run_gpu_step "grid$part" atlas.py nominal "grid$part" "$part" 6 18
done
```

在本机，主要计算均以低优先级单 CPU 线程运行并由 `guard.py` 监测，GPU 作业通过共享文件锁轮班。温控程序定期读取 Linux 温度传感器、系统 CPU 使用率、内存、磁盘以及 NVML 的 GPU 温度、功耗及负载，并在越限时暂停自己的子进程。进入暂停的阈值包括 CPU 80°C、CPU 使用率高于 68%、GPU 68°C、GPU 功耗高于 155 W、近期 GPU 平均负载高于 78% 和可用 RAM 小于 6.25 GiB。阈值不是系统峰值上限，系统负载还包括其他进程。采样文件为 `runs/任务名.csv`。在没有 NVML 的平台，纯 CPU 核分和独立测量可直接使用前面的命令。

## 文件约定

- `models/*.json` 中只有以 `.optiland.json` 结尾的文件是标准镜头。以 `.report.json` 结尾的是锁定评分器输出。
- `*.npz` 的 `z` 是几何坐标，`i` 是玻璃索引，`s` 是光阑槽位，`c` 通常是某一网格上的代理 RMS 或带约束惩罚的估计。投影数据中的 `c` 为用于排序的二次量。`*_rough.npz` 单独保存每个试验过的 `pair` 与 `proxy`。
- 槽位 0 到 3 对应四个曲面，4 对应空气隙平面，5、6、8 对应胶合双片，10 和 11 对应前、后顶点的切平面光阑。15 和 16 是胶合结构的两个端点平面。
- `runs/leaderboard.json` 是公开页面原始数字的快照。`board.py` 可将新的公开摘要输出至标准输出，未调用登录或投稿接口。

### 补充诊断

```bash
python ablate.py
python modes.py plane nominal primary_0
python resources.py
```

`ablate.py` 固定两组几何交叉切换光阑，`modes.py` 在归一化圆形光阑上投影真实光线误差，`resources.py` 只汇总已保存的整机观测。

### 全目录核对、端点光阑复选和短筒对照

```bash
run_cpu_step atlaschecked summarize.py
run_cpu_step planeprojection project.py projected_plane plane
run_cpu_step epseed endpoint_seeds.py --cement
RMS_TIMEOUT=118 run_gpu_step endpoints2 endpoints.py
run_cpu_step endpointref finish.py tangent tanref 12 1e-6
run_cpu_step finalexport exportcheck.py
run_cpu_step altjudge alternatives.py
run_cpu_step compact2 compact.py plane anchor1 anchor6 anchor7 anchor3 anchor5 anchor46 anchor20 firstref_2 first_4 first_5 suite_1 branchB_1
run_cpu_step compactjudge verify.py track225 track150
run_cpu_step auditrest audit.py tanref_1 tanref_2 track225 track150 alt6 alt11 alt15 alt16 firstref_0
python metrics.py
python diagram.py
python render_svg.py
```

`summarize.py` 逐行比较每个分片与全目录组合表，确保无遗漏和重复。`endpoint_seeds.py` 汇集分片优胜者、以平面光阑为基点重新投影得到的前 8,192 个候选和先前分支，同时从胶合初值中每隔 8 个取一个样本。`endpoints.py` 检查 CUDA 与原生 CPU 在四种端点平面模式的输出一致性。空气间隔的同一原始光阑槽位和同一玻璃序列只保留一个起点，个别起点因端面朝向而剔除。不同的原始光阑槽位在映射到同一前平面模式后可保留多套几何。原始脚本次序以每条路径的输入文件齐备为准。

`diagram.py` 用纯 Python 球面交点和矢量折射方程绘制等比例 SVG。`render_svg.py` 是可选栅格化步骤，需要系统的 librsvg、libcairo 和 libgobject。它不会改变镜头数据。

### 焦距余量与局部复核

```bash
run_cpu_step localdiag locality.py
run_cpu_step margin margin.py
python metrics.py
python resources.py
```

`locality.py` 先解析消除末端传感器位移，随后对剩余 6 个变量计算局部梯度和 Hessian。 `margin.py` 固定入瞳，在 13 个不同焦距处重新精修，生成 `runs/efl_margin.csv`，并将 100.999 mm 的方案导出、用官方评分器复核和独立追迹。

### 资源与复现注意事项

全目录 6 个 GPU 分片在获取锁后至退出的保护程序记录时间合计约 876 秒，包含保护暂停时间，排队时间不计入。不能据此推算纯 GPU 核函数耗时或其他参赛者的预算。[整机记录](runs/resources.json)仅反映各次采样，启动阈值和暂停阈值不能限制其他程序的资源使用。一次短筒精修暂停期间，整机 CPU 温度读数达到 91°C。记录中的 GPU 温度最高为 55°C。

首次端点筛选使用逐行读取 NPZ 的方式，切片保留底层数组，内存快速增长触发保护，已主动终止该作业。此尝试没有形成候选数据。当前程序改为将每个源文件的数组各读一次，深拷贝所需的行，随后每批最多 1,024 个候选。复测的[准备阶段](runs/epseed.log)进程峰值 RSS 为 42.8 MiB，[端点 GPU 阶段](runs/endpoints2.log)进程峰值 RSS 为 599 MiB，所记录运行时间 43.88 秒。端点脚本还会在各批次之间检查峰值内存。

`python bundle.py` 在本目录生成包含相对路径和逐文件 SHA-256 清单的 ZIP，并对归档进行 CRC 校验。归档不含本机动态库、虚拟环境和外部依赖。解压后只需核分时，从本文开头的“直接核分”执行即可。
