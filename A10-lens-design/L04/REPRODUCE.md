# L04 复现手册 · 先分清公开示例与论文四题

[问题与已有方法](README.md) · [验收协议](EVALUATION.md) · [作者仓库固定版本](https://github.com/ArjunTeh/automated_lens_design/tree/16c6dd6c0db7067120a92a368df47be5459c7331)

本页命令供以后获准复现时使用。本轮仅静态核对源码、输入文件及论文，未安装、运行或验证环境兼容性。下述行号统一指提交 `16c6dd6c0db7067120a92a368df47be5459c7331`。

## 1. 三种范围

| 范围 | 已具备 | 尚需补齐 |
|---|---|---|
| A. 作者默认示例 | 单一 50 mm 起点、两个 shell 入口、JAX 实现及玻璃目录 | 实际环境、完整性和运行检查 |
| B. 同一起点公平比较 | 公开处方和可读目标函数 | 统一独立评分、同步计时、逐次有效处方保存、多次重复 |
| C. 论文图 8 四题复现 | 论文给出了类别、时间和曲线 | 28、105、135 mm 起点标识，确认 50 mm 对应关系，各题原权重、预处理、采样、计时、原始输出 |

[Reiley 定焦镜头资料库](https://sites.google.com/site/danreiley/photographic-lenses-prime)是论文引用的设计来源之一。相同焦距有多个设计。图 1 的 Nikon 示例不能自动认定为图 8 和 GitHub 使用的同一处方。仅改 focal_length 不会替换初始玻璃和曲面。用替代处方只能称新基准。

## 2. 获取并锁定代码

建议环境为 Linux x86-64、单张 RTX 3090、Python 3.11 和兼容 CUDA 12 的驱动。Python 版本是根据 [NumPy 2.3.4](https://pypi.org/project/numpy/2.3.4/) 与 [JAX 0.5.3](https://pypi.org/project/jax/0.5.3/) 选择的起点，作者未给出完整系统镜像。当前 M3 Mac 无法原样提供这个 CUDA 环境。云机报价见[验收协议](EVALUATION.md)。读取 .zmx 用内置解析器，默认示例不调用商业 Zemax。图 5 的商业对照另计。

```bash
git clone https://github.com/ArjunTeh/automated_lens_design.git
cd automated_lens_design
git checkout --detach 16c6dd6c0db7067120a92a368df47be5459c7331
git rev-parse HEAD
sha256sum data/double_gauss_50mm/US03560079.zmx
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pip freeze > environment.lock
nvidia-smi
python -c "import jax, equinox, optax, optimistix, lineax; print(jax.__version__, jax.devices())"
```

原始文件 SHA-256 为 `edd81c629e3996b71adb960575b549f16f107a0a50f827c23b72abe45257c858`。保留 UTF-16 文件原始字节。核对 SCHOTT、HOYA 目录和玻璃名映射，记录回退折射率。[依赖表](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/requirements.txt)固定 JAX 0.5.3、Equinox 0.11.5、Optax 0.2.6 等，仍有未完全固定的依赖。导入不通过时保留报错与版本，不把修改依赖后的结果写成原环境。设备列表若只有 CPU，不能用来比较原文 GPU 用时。

## 3. 复跑作者提供的入口

在仓库根目录、空白输出目录使用 Bash。两个原脚本分别运行 RESTORE 与逐位置枚举，以及 RJMCMC 与 RESTORE。脚本使用固定结果路径，再次执行前另存旧结果。交互绘图可能需要显示环境，尤其 MH 在保存前调用图形显示。

```bash
source run_brute_force_comparison.sh
source run_mh_comparison.sh
```

**重复实验时改用下面的显式命令，二选一即可。** 此处展示一组种子，按输出路径分离，无需改上游源码。两份 shell 虽读取 SEED 生成字符串，但未传给 Python。直接重复 shell 不能视为独立种子。

```bash
r=101
n=1001
out="results/audit/r${r}_n${n}"
test ! -e "$out" || exit 1
mkdir -p "$out"
python experiments/run_gradient_restore.py --config experiments/config.yaml \
  --out_folder "$out/restore" --niters 500 --local_step_iters 20 \
  --reservoir_size 5 --render_seed "$r" --noise_seed "$n"
python experiments/addrem_enumerate.py --config experiments/config.yaml \
  --out_folder "$out/brute" --niters 10000 --render_seed "$r"
python experiments/rjmcmc.py --config experiments/config.yaml \
  --out_folder "$out/mh" --niters 10000 --render_seed "$r" --noise_seed "$n"
```

上述命令对应**次数预算**，不包含 40 分钟停止器。MH 主链使用 render_seed，声明了 noise_key 不代表实际用它推进主链。枚举对各个位置复用同一个 key。三者的随机过程不同。另可对 RESTORE 加 `--no_projection`，类似论文表 1 的消融。单独 `--no_mutation` 仍有再生，不能当作纯梯度基线。

## 4. 源码与论文对照

| 核查项 | 静态发现 | 对复现的影响 |
|---|---|---|
| 起点 | [加载器](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py#L456-L493)内建名称只有 50mm，也支持目录，使用未排序的目录列表 | 每焦距只放一个已确认的 .zmx 文件。初值和候选池均要记录 |
| 结构计数 | [索引函数](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/primary_sample_space.py#L204-L220)按空气与玻璃区段分组。原始 .zmx 有七个 GLAS 记录，从文件可辨五组，其中两组胶合 | [配置](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/config.yaml)的 2–8 是搜索的组数控制，最多填充至 24 个面。另报玻璃片数、组数和活跃折射面数 |
| 输入清洗 | [解析与清洗](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/zemax_loader.py#L160-L242)合并相同折射率的相邻区间，读标量折射率。追迹器使用 STANDARD 面。原始文件含 STOP 标记 | 保存清洗前后处方。不能按原始 .zmx 在商业软件直接打开的输出判定同一模型 |
| 采样 | [视场定义](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/experiment_utils.py#L112-L180)、[光源分支](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/opt_utils.py#L178-L196)、[环形求积](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/sources.py#L288-L302) | 无穷远、像高 0/7/14/21 mm。默认 leggauss 的 nrays=50 表示 50 环 × 25 方位，每视场 1,250，总共 5,000 条入射样本，未扣无效光线 |
| 变量 | [梯度掩码和回缩](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/experiment_utils.py#L349-L380)把折射率梯度置零，expand_semidiam 开启时半口径由规则重设 | 曲率绝对值上限 0.08 mm⁻¹，半口径上限 20 mm。不能声称同时自由搜索全部玻璃目录 |
| 离散操作 | [变异选择](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/mutation.py#L138-L242)按单片或双片分支，还包含去除胶合层。默认新增单片折射率为 1.6 | 与论文概述的四种操作分开记录实际调用、失败和结构变化 |
| 预算 | [枚举脚本](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/run_brute_force_comparison.sh)、[主循环](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py#L270-L414) | RESTORE 为 500 外步 × 每步 20 次 Adam 更新尝试，另有再生、投影和额外追迹。若触发再生可能丢弃刚计算的局部结果。不能把一万个内步视作一万个保留状态 |
| 枚举 | [主程序](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/addrem_enumerate.py#L120-L185)对每组尝试增和删，按 10000 整除两倍组数分配 | 五组时十条分支各 1,000 步。代码在组后插入，删除按组索引，不能称穷举所有镜头结构 |
| 提案分布 | [枚举参数](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/addrem_enumerate.py#L138-L155)、[实际抽样](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/mutation.py#L520-L541) | 论文枚举新片曲率标准差 0.01 mm⁻¹，厚度均值及标准差各 1 mm。公开枚举 50 mm 配置曲率标准差 0.002 mm⁻¹，厚度均匀采样 0.5–5 mm，随后回缩。不能假定相同 |
| 再生参数 | [概率和终止率](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py#L139-L186)、[参数组装](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py#L548-L596) | 论文取初始密度约 0.5、池容量 5、全局混合参数 0.02、C=2。默认温度 1、tour_lifetime=5、a=0.1，池大小为 k 时全局概率 a/(k+a)，满池约 1.96%。不能把这些参数逐一等同 |
| 隐含约束 | [距离罚项](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/experiment_utils.py#L217-L243)在空气分支取第 0 列，而[字段定义](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/zemax_loader.py#L225-L238)中第 0 列为曲率、第 1 列才是距离 | 存在列索引疑点。原样成绩单列，同时复核真实间隔。修订规则后须重评全部对手 |
| 起点及尺度 | [RESTORE 入口](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/run_gradient_restore.py#L63-L103)先回缩再构造目标，[枚举入口](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/addrem_enumerate.py#L118-L174)另走裁剪与回缩，最小距离参数分别为 0.1 与 1.6 | 原样跑后先比双方初始面表、光束、归一化常数和初始损失。即使原文件相同，也可能使用不同量尺 |

## 5. 评分函数和输出不能只看终端

据[总目标代码](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/experiment_utils.py#L258-L345)和[光线积分](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/opt_utils.py#L229-L294)，在通光量正常、默认权重下，公开代码的目标可简写为

$$
J_{\rm repo}=\frac{S/0.001+50(1-T/T_0)+0.01F}{51.01}+P.
$$

S 和 T 是代码中的 spot 与 thru。T₀ 取起始镜头近轴孔径估计的 2π 倍半径平方。F 在三个非中心场取“质心半径平方与目标像高平方之差”的平方再乘 1/2 求平均，与论文式 4 的向量误差有别。P 为厚度和间隔罚项。片数、体积和总长权重默认均为零。T < 10⁻⁶ 时另有保护分支。

- **采样敏感性。** spot 的权重经过全体归一化后又除以总样本数。只改变 nrays 再直接比总分会改变光斑项尺度。高密度复核应单独计算通量归一的物理 RMS。四个场的总通光也不能代替边缘视场有光。
- **RESTORE。** 查看 config.yaml、loss_hist.npy、time_hist.npy、tour_hist.npy、chain_hist 和 final_reservoir。默认完整运行应有 501 个损失和 500 个时间值，首项为起点。chain_hist 只含起点及部分再生前状态。函数内部维护的 best_state 不在返回值中，历史最小数值未必对应已保存处方。[保存入口](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/run_gradient_restore.py#L110-L157)
- **枚举。** [更新函数](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/experiment_utils.py#L441-L460)先计算损失再更新，返回新处方及更新前的损失。[归档代码](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/addrem_enumerate.py#L82-L94)取最后两者保存。存在一步错位风险，必须复评所有 add/rem 的最终 NPZ。post_process_iters=0 时无额外 post 结果属预期。
- **MH。** [输出逻辑](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/experiments/rjmcmc.py#L204-L224)对接受状态按损失降序取展示项，落盘却按全轨迹升序取五项。展示窗口可能不代表最优。检查零接受情况、重复状态和落盘完成情况。
- **处方格式。** [NPZ 字段](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/chainstate.py#L38-L69)保存归一化镜片数据。[反归一化](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/dlt/primary_sample_space.py#L47-L63)需将曲率和距离分别乘回记录的尺度，其余列不变。ray_log_den 为负损失。诊断图的[绘图函数](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py#L495-L507)写死 50 mm 和像高 0/8/12，并非主目标四场。
- **验收条件。** 输出文件有可还原的有效处方，统一复评结果可重复，偏差有解释，起点输入和预算均可追溯。任何一项不成立，只保留为诊断记录。
