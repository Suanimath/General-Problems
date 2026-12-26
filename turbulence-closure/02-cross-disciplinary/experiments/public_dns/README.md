# 一帧粗场能否预测跨尺度能量传输？

[研究首页](../../README.md) · [推导](../../COMPLETION.md) · [公开数据](https://doi.org/10.5281/zenodo.17173020) · [评分协议](PROTOCOL.md) · [候选与成本判据](LOCK.md) · [独立复算](../audit_dns/HOLDOUT.md) · [逐帧查看](../../evidence.html)

**在 Jakhar、Guan 与 Hassanzadeh 四工况的 80 张公开测试快照上，band 的局部能量传输空间相关为 0.920108，超过论文最强同任务对照 NGM6 的同代码重评值 0.786754。** 每帧的相关和相对误差都改善。比精确反滤波 LL 的相关高 0.033150，比第十二阶梯度模型高 0.129883。论文未提供逐帧分数，原图与本次基线也有差异。以下结论限于公开文件和指定口径。[文献核对](../../LITERATURE-AUDIT.md)

**计算预算会改变选择。** 限制为 NGM6 的 18 个名义变换时，`tight` 达到 0.881491，实测在两个尺寸上也都较快，但略逊于更贵的 LL。指定的轻量候选 `patch` 未通过两个网格均节时的判据。预列变体 `patch9` 达到 0.906476，这台机器上两个尺寸都较快，但约需 21 个名义变换。查看结果后才显出它的成本优势，不能代替 `patch` 作事前验证。

## 1　比较对象

[原文图 2](https://arxiv.org/pdf/2509.20365v3#page=4)关心一张粗场能否还原亚格应力与涡量通量，进而判断哪些位置向外传递动能，哪些位置发生回传。对比的模型只拿当前过滤涡量 $\bar\omega$ 和网格，预测时不接触细场、真值统计、真实应力或历史状态。只用 Case 1、3 的训练文件手工选择设置，另见[开发披露](LOCK.md)。没有训练权重文件。

在 $[0,2\pi)^2$ 双周期区域，速度无散，均值为零。前向 Fourier 变换除以点数。按 $g=\exp[-(4\pi/N)^2|k|^2/24]$ 滤波并保留两方向 $|k_j|<N/2$ 的方形，去掉粗 Nyquist 行列。以 $G$ 表示滤波和粗化。按[作者脚本](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/blob/0e26edc907a86a10e2617c9d4e31d79ee5788f4f/scripts/filtering_2D_FHIT.m)的同点约定，先在原网格相乘再滤至粗网格，减去滤后场在粗网格上同点相乘的值，

$$
\tau=G(u\otimes u)-\bar u\otimes\bar u,\quad
P_\tau=-(\tau_{11}-\tau_{22})\partial_x\bar u_1
-\tau_{12}(\partial_y\bar u_1+\partial_x\bar u_2).
$$

每帧在整个粗网格计算中心化 Pearson，再对每例 20 帧算术平均，最后四例等权。相对误差先逐帧求 $\|\hat P-P\|_2/\|P\|_2$ 再平均。比值 $\rho$ 先在各工况合计预测与参考的空间均值，两者相除，再对四个比值等权平均，理想为 1。逐帧先相除的另一口径列于 `pt_mean_ratio`。两侧均用作者 MATLAB 的 $P_Z=-\sigma\cdot\nabla\bar\omega$ 符号。原始行见[逐工况表](tables/test/summary.csv)。

| 工况 | DNS → LES | NGM4 | NGM6 | LL | tight | patch | patch9 | **band** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024² → 128² | 0.709911 | 0.736255 | 0.862686 | 0.858239 | 0.886569 | 0.893292 | 0.908833 |
| 2 | 1024² → 128² | 0.729077 | 0.747439 | 0.879977 | 0.875005 | 0.888272 | 0.893629 | 0.908074 |
| 3 | 1024² → 512² | 0.848973 | 0.872421 | 0.925257 | 0.920075 | 0.936547 | 0.942169 | 0.951798 |
| 4 | 2048² → 512² | 0.762590 | 0.790901 | 0.879911 | 0.872645 | 0.889255 | 0.896814 | 0.911727 |
| **等权** | **80 帧** | **0.762638** | **0.786754** | **0.886958** | **0.881491** | **0.900161** | **0.906476** | **0.920108** |

## 2　效应大小和限制

| 方法 | $P_\tau$ 相对误差 ↓ | 符号一致率 ↑ | $\rho_\tau$ | $\rho_Z$ | 各例 $\lvert\rho_Z-1\rvert$ 均值 ↓ | 减 LL 后残差相关 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| NGM4 | 0.640489 | 66.02% | 0.614775 | 0.990032 | 0.009968 | 0.029570 |
| NGM6 | 0.603899 | 67.49% | 0.775326 | 0.988857 | 0.011143 | 0.053647 |
| LL | 0.451440 | 81.19% | 0.878749 | 0.987368 | 0.012632 | 未定义 |
| tight | 0.461453 | 80.81% | 0.963181 | 1.023179 | 0.023179 | 0.068557 |
| patch | 0.426790 | 82.68% | 0.967537 | 1.028204 | 0.028204 | 0.391209 |
| patch9 | 0.412507 | 83.17% | 0.967518 | 1.028151 | 0.028151 | 0.428967 |
| band | 0.381644 | 84.52% | 1.015199 | 0.984675 | 0.020395 | 0.539050 |
| TV_matched | 0.380091 | 84.55% | 1.015910 | 0.984558 | 0.020509 | 0.543204 |

- **配对差。** 相对 NGM6，band 的 Pearson 增加 0.133354，逐帧最小增量 0.068632。相对二范数误差的均值减少 0.222255，即 **36.80%**。相对 LL，平均相对误差降低 **15.46%**，逐帧最小相关增量 0.012776。`patch` 对 LL 相关胜 79/80，唯一退步为第 2 例下标 12，差约 −0.00170。[逐例和留一结果](tables/test/paired.csv)
- **不确定性。** 相对 NGM6，固定四例逐例循环抽取长 4 的连续块，50000 次重采样的 2.5%–97.5% 分位为 **[0.127901, 0.139038]**。相对 LL 是 [0.031314, 0.034991]。改用块长 1、2、5、10，前一增量全部端点约落在 [0.127506, 0.139754]。去掉任意一个工况，差在 [0.120279, 0.151346]。[区间表](tables/test/intervals.csv)只描述固定来源下的重复抽取。数据没有证明轨道彼此独立，即使把四例当作独立符号试验，最小单侧概率也只有 $1/16$。
- **牺牲项。** band 的局部 $P_Z$ 相关从 0.984597 增至 0.994721，但各例平均传输比与 1 的绝对偏差从 0.011143 增至 **0.020395**。若逐帧先取绝对值再平均则从 0.011156 增至 0.020683。应力 $\tau_{12}$ 相关从 0.998941 增至 0.999603，接近饱和。
- **内部强对手。** `TV_matched` 把平滑总变差补全的高模速度范数调至与同帧 band 预测相同，保留其余项。其总分 **0.920672**，比主候选高 0.000564。band 只赢 26/80 帧。去掉收支修正也可达到 0.920383，固定协方差约 0.92045。未对 `TV_matched` 单独计时或做滚动验证。`TV` 本身为 0.918157。去掉定向补全的 `no_score` 降至 0.887861。[对照定义](controls.py) · [完整分数](tables/test/summary.csv)
- **未按测试结果重选模型。** 主候选、轻量候选、计时顺序和比较口径以项目提交 `faac7e4` 为准。附加检查与此记录分开。冻结是项目内部版本记录，未在外部注册。

## 3　每帧成本

下表计时的任务统一为**从归一化粗涡量谱到五个实空间分量**。输入转换、评分与输出文件读写不计入，所有预测中的分数阶导数、权重、补全、协方差、收支和必要的前后变换都在计时内。五分量的内核成本不等同于只计算一个标量或推进一次 LES 的成本。真实滚动时间见[原始在线比较](../rollout/README.md)和[共用 C++ 时间推进](../fused/README.md)。

| 同点方法 | 名义变换数 128 / 512 | 128² CPU ms | 512² CPU ms | 128² 配对比 | 512² 配对比 | 128² / 512² 墙钟 ms |
|---|---:|---:|---:|---:|---:|---:|
| NGM6 | 18 / 18 | 1.086 | 154.67 | 1 | 1 | 1.087 / 158.68 |
| NGM12 | 42 / 42 | 4.092 | 415.09 | 3.783 | 2.622 | 4.169 / 420.34 |
| LL | 27.50 / 27.17 | 1.104 | 168.92 | 1.050 | 1.092 | 1.122 / 171.13 |
| tight | 17.75 / 17.71 | 1.027 | 102.11 | 0.926 | 0.660 | 1.029 / 104.73 |
| patch | 20.18 / 20.13 | 1.265 | 120.34 | **1.152** | **0.770** | 1.276 / 121.61 |
| patch9 | 20.96 / 20.90 | 0.909 | 121.81 | 0.851 | 0.795 | 0.910 / 122.95 |
| band | 42.66 / 42.01 | 1.691 | 399.53 | **1.539** | **2.581** | 1.692 / 414.86 |

[原始用时](data/timings/) · [计划创建与核对](data/timings/setup.json) · [分位数及重抽样](tables/test/cost.csv) · [同预算筛选](tables/test/limits.csv)。单颗 Intel Core Ultra 7 270K Plus，Linux x86_64，逻辑 CPU 3，FFTW 3.3.10 单线程、ESTIMATE 计划、GCC 13.3。两种尺寸各取两个工况下标 0、5、10、15 的八个输入，循环 4 轮，共 32 次，每次随机排列方法，128² 每次连算 8 帧，512² 算 1 帧。用时是单帧中位数，配对比是先对每轮除以 NGM6 再取中位数。两者通常不能直接相除。机器还有其他作业。未锁 CPU 频率或独占缓存，不应外推到所有处理器。

- `patch` 两种尺寸的 CPU 配对比重抽样范围 1.098–1.298、0.741–0.802。`patch9` 为 0.806–0.877、0.763–0.824。128² 上 144 比 140 的临时网格更快，可能与 FFT 长度分解、缓存及内存行为有关，本实验没分离其原因。名义工作量和实际耗时需分别比较。
- 同点 18、21、43 个原网格实变换的上限下，`tight`、`patch`、`band` 各自可进入相应档位。43 档也容纳 NGM12。`band` 未满足同点 NGM6 的 CPU 或 18 变换预算。计时只统计推理。没有离线权重拟合的时间，早期探索、人工选择和验证有成本，未计入推理时间。
- **3/2 去混叠敏感性。** 参考和候选的粗乘积都先投影，NGM6 的相关升至 0.877775，band 为 0.915088，仍在全部 80 帧胜出，差 **0.037313**。LL 为 0.881326。二者名义变换量按 NGM6 / band 分别为 61.075 / 60.985 和 60.114 / 59.937。band 配对 CPU 比为 0.483 和 1.357，后者更慢。该表绝不能拿投影版分数与同点版分数交叉相减。

## 4　从局部指标到物理解释

1. **细丝提供了部分相位信息。** 指定的方环只含缺失动能的 20.42%、缺失拟涡能的 11.97%。环内速度、涡量的预测与真值夹角余弦平均 0.557 和 0.560。相对于将环内模态置零，平方误差分别下降 30.99%、31.33%。这个降幅仅指窄环。减去 LL 后的通量残差相关 0.539，残差相对误差 0.844，仍有明显差距。[隐藏频带表](tables/test/recovery.csv)
2. **涡量右端。** 按每帧先归一化，再对帧平均，$\|R_m-R_*\|_2/\|R_{LL}-R_*\|_2$ 在 band 上为 0.7944，80/80 帧小于 1。NGM6 同点应力为 1.352，投影后约 0.9999。band 的应力取旋度和通量取负散度的相对不一致性最大约 $1.14\times 10^{-14}$。`patch` 平均约 0.0207，源于求积混叠，不建议将其直接作为长时求解器。[右端指标](tables/test/rhs.csv) · [胜出率](tables/test/rhs_rates.csv)
3. **物理保护与误差。** 在冻结方向上，80/80 帧触发收支保护，5/80 帧协方差系数达到上限 0.75。改正约束作用在去高斯响应的可见涡量坐标中，不能等同于 $P_\tau$ 的符号约束。数值收支残差、容许半离散界与完全离散局限见[收支](tables/test/guards.csv)、[推导](../../COMPLETION.md)。离散采样会造成原点依赖，[训练场测试](../rollout/SHIFT.md)和[等变修正](../symmetry/README.md)单独报告。
4. **同一点附近的竞争者。** [附加方案](CHALLENGERS.md)比较用粗场估计的 Reynolds 项和使用额外 DNS 信息的诊断。另有最大平方范数归一化及细场去混叠的灵敏度检查。[对照结果](tables/test/challengers.csv)不能替换完整 NGMR 输运模型在原论文的结果。


## 5　为何不直接用论文图上的数字作分母

[PRL 图 2](https://arxiv.org/pdf/2509.20365v3#page=4)的 NGM4、6 柱高约为 0.789、0.812。四例同权重评为 0.762638、0.786754。原图没有给出相同文件每张快照的精确分数。逐例平均传输比与[表 S1](https://arxiv.org/src/2509.20365v3/anc/PRL_GM_SI.pdf#page=3)接近，没有全部吻合。

| 工况 | S1 的 NGM4 / NGM6 | 重评 NGM4 / NGM6 | band | FDNS 的 $P_\tau$ 均值 | FDNS 的 $P_Z$ 均值 | 带外拟涡能流入 / 损失 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.60 / 0.75 | 0.6180 / 0.7752 | 1.0088 | −0.000631 | +0.981 | 0.957 |
| 2 | 0.59 / 0.74 | 0.5801 / 0.7353 | 1.0276 | +0.002407 | −3.523 | −1.009 |
| 3 | 0.69 / 0.85 | 0.6817 / 0.8474 | 1.0021 | −0.000918 | +25.087 | 1.002 |
| 4 | 0.58 / 0.74 | 0.5793 / 0.7434 | 1.0223 | +0.001375 | −32.060 | −1.002 |

- 把工况权重改成各自粗网格边长，NGM4、6 为 0.788524、0.813698，读数很近。按点数加权则为 0.800706、0.826378。**没有证据能据此反推出原文使用边长权重。** 改聚合方式、先去混叠、把不同口径的参考与预测混合都会影响结果。详见[权重表](tables/test/weights.csv)、[四种乘积组合](data/diagnostics/orientation.csv)。正式结果只用预设的四例等权。
- 统一按 MATLAB `[T,Y,X]` 对应 h5py `[X,Y,T]` 的说明读取。第 2、4 例的平均流向与另两例相反，锐截止外的拟涡能流入亦接近损失的负值。坐标定向、原始文件约定或统计状态都可能影响解释。当前记录不足以替原始数据改号，物理方向的描述需保留这一疑问。
- [反号检查](ORIENTATION.md)中，对称网格交换轴却不对伪标量变号，等效于完整反射后再令 $\omega\mapsto-\omega$。NGM6 和 LL 的相关不变。band 的非线性收支修正会响应符号，故重算预测。在四例 16 种整例正反号组合中，宏平均相关落在 **[0.919712, 0.920336]**，每一种对 NGM6 与 LL 仍是 80/80 帧胜。[方向敏感性表](tables/test/direction.csv)

## 6　核验与复现

两个相互独立编写的程序从原始 HDF5 读取。这里用实变换与五分量，另一套[独立代码](../audit_dns/README.md)使用复速度与复应力。两者只对齐同点 14 种方法的公共记录。80 张输入的字节摘要相同，13600 个数值最大绝对差 $4.79\times 10^{-12}$ 以内，主相关差 $5.38\times 10^{-14}$ 以内。[按方法和字段核对](tables/test/crosscheck.csv)不包含其它未独立实现的消融。单独用 [C++ 验证](validate_cpp.py)对计时内核的全部输入和五分量进行核验。独立实现能发现公式和索引错误，不能使同一个数据集变成独立轨道。

[源文件清单](data/datafiles.csv) · [逐帧 SHA-256](data/fingerprints.csv) · [16 个开发帧](data/development/) · [80 个测试帧的所有指标](data/test/) · [计时原始记录](data/timings/) · [测试结果汇总](tables/test/)。对应下载文件的 200 张训练、80 张测试之间没有检测到字节完全重复。未下载另外两套训练文件，没有假定相邻帧独立。GitHub 样例与训练帧重合问题已在冻结文件披露。

**无原始数据时**，在本目录可从逐帧输出重新计算表格。`OUT` 用一个全新目录。归档程序不覆盖同名原始结果。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT="$(mktemp -d)"
python summarize.py data/test "$OUT"
python crosscheck.py data/test ../audit_dns/data/holdout "$OUT/crosscheck.csv"
python cost.py data/timings "$OUT" --summary "$OUT/summary.csv"
python provenance.py data --check data
python robustness.py data/test data/diagnostics "$OUT"
python challengers.py data/diagnostics "$OUT/challengers.csv"
```

**有网络与磁盘时**，按[复现总说明](../../REPRODUCE.md)准备 Python、C++17、libfftw3-dev 和 curl。脚本按 ZIP 字节范围提取指定文件并核对长度和 CRC32。若镜像不支持 Range，按 [Zenodo 文件页](https://zenodo.org/records/17173020)下载 Case1–4 压缩包，取出各 `test.mat` 和第 1、3 例 `train.mat`，重命名为清单中的 `Case1-test.mat` 等，核对 SHA-256。这里的分支只写新目录。

```bash
DNS="$(mktemp -d)"
RUN="$(mktemp -d)"
python fetch.py "$DNS" train 1 3
python fetch.py "$DNS" test 1 2 3 4
python assess.py "$DNS" "$RUN/development" train 1 3
python assess.py "$DNS" "$RUN/test" test 1 2 3 4
python provenance.py "$RUN" --inventory "$DNS" --check "$RUN"
python summarize.py "$RUN/development" "$RUN/dev_tables" --split train
python summarize.py "$RUN/test" "$RUN/tables"
python crosscheck.py "$RUN/test" ../audit_dns/data/holdout "$RUN/tables/crosscheck.csv"
g++ -std=c++17 -O3 -fPIC -shared -march=native -fno-math-errno -ffp-contract=fast \
    -Wall -Wextra speed.cpp -lfftw3 -o "$RUN/band.so"
BAND_LIB="$RUN/band.so" python -m pytest -q -p no:cacheprovider
python timing.py "$RUN/band.so" "$DNS" "$RUN/timings" --cpu 3 --rounds 32 --split test
python cost.py "$RUN/timings" "$RUN/tables" --summary "$RUN/tables/summary.csv"
python validate_cpp.py "$RUN/band.so" "$DNS" "$RUN/test" "$RUN/tables/validate_cpp.csv"
python orientation.py "$DNS" "$RUN/diagnostics"
python diagnostics.py "$DNS" "$RUN/diagnostics" 1 2 3 4
python robustness.py "$RUN/test" "$RUN/diagnostics" "$RUN/tables"
python challengers.py "$RUN/diagnostics" "$RUN/tables/challengers.csv" --dns "$DNS" --raw "$RUN/test"
```

在其他机器上换成可用的单个逻辑核。`crosscheck.py` 默认核对这里生成的分数与已归档的独立复算。若需连另一套也从头计算，见[独立复算步骤](../audit_dns/HOLDOUT.md)。

### 6.1　作者程序与计时内核的交叉检查

- 逐帧调用作者 [py2d 的 Gaussian 梯度模型](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/gradient_model.py) `TauGM4/6`、`SigmaGM4/6` 和 [局部传输函数](https://github.com/envfluids/py2d/blob/443b30833babd852add00ddba269eeade3b6dc07/py2d/apriori_analysis.py)。用未经改写的 NumPy 分支、`spectral=False` 的场输入、`dealias=False`。四例等权下 $P_\tau$ 相关为 0.762637822723 和 0.786754098239，逐帧与本项目之差均小于 $8\times10^{-16}$，预测功率场的相对差不超过 $2.46\times10^{-14}$。[160 条记录](tables/test/py2d.csv)。该检验沿用我们的输入、滤波、参考和打分，可排查梯度公式与局部收缩的实现差异，原图的样本、处理与汇总方法仍待确认。
- 在 80 个真实输入上逐一比对单线程 C++ 与 Python 的 17 种模型及离散组合。6800 个分量场中最大相对二范数差为 $2.03\times10^{-13}$ 以内，8 项评分最大绝对差为 $1.04\times10^{-11}$ 以内。计时用的输入谱没有发生改变。[1360 条核对记录](tables/test/validate_cpp.csv)

重做作者程序核查需额外安装 CPU 版 JAX（上游模块导入依赖）。脚本启动时核对 [8 个上游文件](py2d.sha256)。在上一节的同一终端和 Python 环境继续。

```bash
python -m pip install 'jax[cpu]==0.12.2'
SRC="$RUN/py2d"
git clone https://github.com/envfluids/py2d.git "$SRC"
git -C "$SRC" checkout --detach 443b30833babd852add00ddba269eeade3b6dc07
python upstream.py "$SRC" "$DNS" "$RUN/tables/py2d.csv" --raw "$RUN/test"
```
