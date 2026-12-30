# Teh 等人公开 50 mm 示例的 Linux 复现

## 范围和来源

[作者项目页](https://dvicini.github.io/automated-compound-lens-design/)及[论文第 5–6 节](https://arxiv.org/html/2509.23572v1)描述了可变维度的球面镜组设计。局部梯度步骤的收益影响随机再生概率。再生可从历史候选池取样并执行增删、胶合或拆分。用近轴投影修复拓扑变换后的大幅离焦，再用真实光线求值。

锁定 [GitHub 提交 16c6dd6c0db7067120a92a368df47be5459c7331](https://github.com/ArjunTeh/automated_lens_design/tree/16c6dd6c0db7067120a92a368df47be5459c7331)。读取原版 US03560079.zmx，SHA-256 为 `edd81c629e3996b71adb960575b549f16f107a0a50f827c23b72abe45257c858`。在该提交上，[run_brute_force_comparison.sh](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/run_brute_force_comparison.sh) 给 RESTORE 500 个外步，每步计算 20 次 Adam 更新。作者默认配置的 2,000 外步被这个比较脚本覆盖。两种子均为 1，候选池容量 5，温度 1，启用变异和投影，后处理为 0。

[论文](https://arxiv.org/html/2509.23572v1)给出 RTX 3090 上 40 分钟 12,000 次迭代、固定池容量 5、γ=0.02、C=2。图 8 的四题缺少本次可直接核对的原始处方身份、完整运行序列及逐题机器可读分数。[开源脚本](https://github.com/ArjunTeh/automated_lens_design/blob/16c6dd6c0db7067120a92a368df47be5459c7331/mcmc/gradient_restore.py)中第 i 次再生取随机初始而非从池取样的概率为 0.1/(池中个数 + 0.1)，满池时约 1.96%，杀灭率中使用配置的 tour_lifetime=5。运行公开示例不能据此推断复现了图 8 的时间曲线。

此前 [Mac 记录](../mac-partial/README.md)止于 70 步，缺少完整池和重启所需的优化器状态。另一个本机实验目录仅找到 Linux 两次三步 CPU 试跑及一次 CUDA 目标起点重放。三步 CPU 试跑的最终池首均为 0.7224633476126415，CUDA 起点为 0.7224633476126411。只引用可读元数据和原始轨迹，未加载旧断点。

## 复现实验环境

仅使用本机现成的 Python 3.12.3、JAX 和 jaxlib 0.5.3、Optax 0.2.6、Equinox 0.11.5、Optimistix 0.0.7 等依赖。CUDA 环境另用 JAX CUDA 12 PJRT 与插件 0.5.3、nvcc 12.8.93 及现有 CUDA 12.8 动态库。CPU 进程从隔离的符号链接目录导入同一套 Python 包，排除 CUDA 插件。没有写入系统 Python。第一次准备独立环境时找到了完全匹配的旧环境，已结束多余的下载并清理临时文件。

[workflow.py](workflow.py)对上游工作树、提交、输入哈希、实际设备、目标和镜头数据的双精度进行检查。新跑在原版 jump_restore 的现有回调处记录轨迹和私有断点，不改优化步、投影、目标函数和判分。只关闭最后绘图。断点只用于本次本机、同一所有者目录、相同代码和设备签名的中断恢复，不公开，不能从任意来源加载。若重启，保留上次快照与重复后缀的证据，另计重复工作。计时包括导入、JIT、同步、回调、保存与资源暂停。排队、准备环境和重放另外记录。

前向预算按代码路径核算。主循环包含 500×20 次目标与梯度，即使该外步最终再生也计入。还需计入每次入口三次初始化求值，每次变异尝试的一次求值及每个 mu0 重启的一次求值。每次目标用四场、每场 50×25 条入射光线，共 5000 条。这个数量是发射量，无法推导每次被拒光线实际经历的曲面数、牛顿迭代次数、自动微分回放和启动时编译成本。

## 可执行过程

在本目录内准备一个干净的作者工作树。RESTORE_ENV 指向已安装固定依赖的 Python 3.12 虚拟环境，RESTORE_NV 指向 CUDA 12 Python wheels 的 nvidia 目录。CPU 配套运行无需 GPU 队列。GPU 调度遵循本机 cuda-gpu-queue 技能。先核查资源，避免重复提交相同任务。

```bash
mkdir -p .work
git clone https://github.com/ArjunTeh/automated_lens_design.git .work/source
git -C .work/source checkout --detach 16c6dd6c0db7067120a92a368df47be5459c7331
gpuq resources --vram 4G --dataset 5M --scratch 1G --results 100M --source public
gpuq submit --name restore50-teh --vram 4G --sm 20 --no-retry -- bash execute.sh cuda gpu1_500 500 opt
```

原过程退出成功后再用 [post.py](post.py) 运行二次审计。CPU 重放使用原版 JAX 目标和独立的 NumPy 验证器。需要在 CUDA 上逐条重放时另用 GPUQ 运行同脚本的 cuda replay 选项。

```bash
bash execute.sh cpu gpu1_500 500 verify
bash execute.sh cpu gpu1_500 500 replay
```

主结果按作者 final_reservoir 的首个候选报告。末状态和历史最小值单列。[verify.py](../verify.py) 采用解析球面交点。若独立损失误差超过 1e−7，再用 [diagnose.py](../diagnose.py) 检查有限牛顿迭代次数的影响。复算 13 场、100×50 和 200×100 两档光瞳，并同时报告平均 RMS、最差场与通过面积。竞赛的三色同像面结果和适配代码另见 [R5REST](../../../Optiland-RMS/round3/R5REST.md)。


## 本轮进度记录

2026-12-28 13:32 UTC，独立锁定的 500 步作者示例在 [CPU 第一次](runs/cpu1_500_opt.log) 与 [CPU 第二次](runs/cpu2_500_opt.log) 都完成了双精度初始损失读数，随后于首次优化 JIT 编译期间触及主机可用内存保护。第二次记录的初始损失为 0.7224633476126415，最后可用内存为 2.58 GiB。两次都未完成第一个外步，不能视为 500 步成绩。CUDA 原始作业仍在 GPUQ 等候，保留原任务，不重复提交。以上中断成本和 CPU 读数不混入正式的 GPU 比较。

三色挑战的 CPU 补充研究通过 [run_cpu.sh](run_cpu.sh) 和通用温度、负载及内存守护执行。该入口在串行锁之后再次检查资源，避免上一项作业触发内存保护时下一项立即跟随启动。它只处理附属的竞赛适配器，独立于作者训练脚本。

