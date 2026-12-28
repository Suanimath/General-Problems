# Optiland RMS 实验记录

2026-12-27，本地搜索，未向网站提交。评分参考 [挑战页](https://www.optiland.org/competitions) 和 [评测器](https://github.com/optiland/challenges-eval/tree/9276cf30d26a7f38df0ac9a89e07c323e60e23fa)。参考 Cooke 三片镜复算为 6.040034708678789，匹配公开值，见 logs/reference.report.json。此前非锁定安装的结果不计入。

## 算法

从此前双高斯研究迁移了玻璃连续松弛、离散换材与几何补偿的方法。针对 50 mm 比赛重新实现球面追迹。6 片空气间隔镜片，光阑在第 3、4 片之间。25 个参数控制 12 个曲率、11 个厚度及间隔、光阑相对位置、离焦。近轴矩阵将焦距归一到 49.56 mm，F 数取 4.074。约束通过逐级增加罚权引入。搜索只采样部分视场和光瞳，最后用官方程序独立审查约束、全光瞳和评分。

1. survey.py 以 Dirichlet 分布拆分三组光焦度，5 批各 1024 个起点。mixed.py 在玻璃的 d 线折射率、F−C 色散和相对部分色散的线性组合上松弛，使用凸包和逐步增强的目录距离惩罚。refine.py 对 288 个候选加密光瞳，投回目录。连续解或非有限值均不参与最终计分。
2. project.py 对材料扰动求局部最优几何补偿。若 A 和 C 分别是几何和材料雅可比，D=[C,r]，则 T=−(AᵀA+λW)⁻¹AᵀD。将 D+AT 和正则化项堆叠做 QR，用 19 维向量筛选换材。每个起点抽取 8 万组六片组合，再对入选处方做非线性优化。
3. shared.py 借鉴 [OpenAI 算术张量几何手稿](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md) 的共享索引代价。这里的六索引张量是六片玻璃选择对应的局部预测代价。对每片 24 种材料的响应做联合 SVD，把振幅达该模式最大值 23% 的镜片视作共享模式的参与者。两组视为相距 1 的两个点，跨组模式的凸包半周长取 1，组内为 0。枚举 10 种三三划分，最小化跨组模式的 log₂(1+振幅/10⁻⁵) 之和。每侧从 24³ 项压缩至 768 项，再用 KD 树匹配互补向量。振幅权重、阈值和分组都是启发式选择，未使用原文的数论假设或证明下界。
4. league.py 在 GPU 上保留 32 种选材，按排名偏置抽样、交叉、邻域变异，部分候选按薄透镜光焦度补偿曲率。每代 512 个候选，98 步阻尼最小二乘。finalize.py 对前 8 个解比较高密度精修前后的误差。代理损失含机械罚项，官方 M 才是最终依据。

## 对照与限制

首轮用同一批 GPU FP64 运算，每臂 10 个相同起点，各 48 个候选，155 步，CPU 分组开销未等时控制。固定前后三片与共享分组的最佳官方分数分别为 0.00024897509 和 0.00022046376。按每个起点最佳代理值比较，共享分组 2 胜 3 负 5 平。第二轮 14 个起点，两臂均启用几何补偿热启动。把每侧 768 个名额中的 576 个改用对侧协方差白化筛选，最佳代理值均为 0.334307 µm，未见额外收益。见 logs/rmsS 和 logs/rmsA。最终种群混合多个来源，不能把整体提升归功于分组。榜单设计的计算量未知，不能作等预算效率结论。

早期半光瞳水平质心错误已改为按镜面对称固定为零。早期色散坐标也曾调整，历史种子只用作热启动，旧代理值不作横向比较。对追迹失败的雅可比缓冲区已改为零初始化。光斑为几何光学结果，无法直接代表衍射 MTF、量产公差或可采购性。

## 复核

在此目录执行。评测运行使用 Python 3.12.3，官方参考测试为 3.12.14。以官方 engine_lock.json 检查版本、源码及目录哈希。GPU 搜索环境另装 CuPy 13.6，使用 RTX PRO 4500 Blackwell，双精度，CPU 负责组合筛选、末端精修和独立评分。硬件监控记录见 logs 下的 usage 文件。

```bash
git clone https://github.com/optiland/challenges-eval.git /tmp/opt-eval
git -C /tmp/opt-eval checkout 9276cf30d26a7f38df0ac9a89e07c323e60e23fa
python -m pip install -r /tmp/opt-eval/requirements-lock.txt
export PYTHONPATH=/tmp/opt-eval
python /tmp/opt-eval/challenge_evaluator.py best.optiland.json --challenge rms
g++ -march=native -O3 -fPIC -shared -fno-math-errno trace.cpp -o trace.so
python verify.py best
```

从已存检查点复验搜索时在副本运行，输出会覆盖同名文件。早期种子在 starts 下。完整重跑受硬件和数值库差异影响。

```bash
export NVIDIA_TF32_OVERRIDE=0
python project.py
python shared.py
python league.py E 10 project shared L
python shared.py adaptive
python league.py F 9 E adaptive
python finalize.py F
python submit_local.py best
```

submit_local.py 只写本地文件并调用评测器 API。每个候选的 .json 存选材和参数，.optiland.json 为独立镜头文件，.report.json 为完整评测结果。
