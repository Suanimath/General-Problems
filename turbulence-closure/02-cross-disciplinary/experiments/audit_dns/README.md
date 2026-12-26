# 公开 DNS 独立复核 · 离线局部能量转移

**正式保留集结果**　冻结版本 `faac7e4` 在四个工况各 20 帧上重评。主候选 `band` 的局部能量转移空间 Pearson 平均 **0.920108**，比重算的 NGM6 高 0.133354，比只用精确可见带反滤波的 LL 高 0.033150。两组比较均为 80 帧全胜。拟涡能域均值比偏差同时增大。结论限于这批真实 DNS 快照的同点离线诊断，未评估这里各 Python 实现的相对速度或长期滚动稳定性。

[全部 1200 条逐帧记录](data/holdout/frames.csv) · [分工况指标](data/holdout/metrics_per_case.csv) · [四例均值](data/holdout/overall.csv) · [配对差](data/holdout/paired.csv) · [保留集细节与复现](HOLDOUT.md)

| 方法 | $P_\tau$ Pearson | $P_\tau$ 相对均方根误差 | 能量转移比 | 拟涡能转移比 | 拟涡能比分例绝对偏差均值 |
|---|---:|---:|---:|---:|---:|
| NGM4 | 0.762638 | 0.640489 | 0.614775 | 0.990032 | 0.009968 |
| NGM6 | 0.786754 | 0.603899 | 0.775326 | 0.988857 | 0.011143 |
| LL | 0.886958 | 0.451440 | 0.878749 | 0.987368 | 0.012632 |
| compact | 0.884688 | 0.454938 | 0.963148 | 1.023167 | 0.023167 |
| patch | 0.900161 | 0.426790 | 0.967537 | 1.028204 | 0.028204 |
| band | 0.920108 | 0.381644 | 1.015199 | 0.984675 | 0.020395 |

**符号限制**　按固定的 MAT 读取方向，Case 1、3 的 FDNS 能量转移均值全负、拟涡能转移均值全正，Case 2、4 完全相反。仅靠这些文件无法区分轴序、涡量符号约定和物理传输差异。收支阻尼使用有符号的量，本文保留原始方向，不把结果外推到未核对的坐标约定。详见[方向核查](HOLDOUT.md)。

平均转移比先按每个工况对空间均值求和再相除，最后四例等权平均。拟涡能比的最后一列先对每个工况取 $|R_Z-1|$。相邻帧相关，不能把 80 帧胜负外推为 80 次独立验证。成本候选 `patch` 对 NGM6 胜 80 帧，对 LL 胜 79 帧。Case 2 的下标 12 帧，`patch` 比 LL 低 0.001697。

**数据与独立性**　[计算前约定](PLAN.md) 的 SHA-256 为 `32f739972facc1acebe020e3f7124852d56e84f8ee2fcbb5e9533d9fee2cf699`。采用独立的复速度和无迹应力算法，逐帧只把高斯滤后粗涡量交给闭合模型。统一为相同顺序的双精度字节后，80 个保留帧各不相同，与实际下载的 Case 1、3 共 200 个训练帧无完全重复。第 1–5 节记录计算方法和开发阶段的核对。K1 与训练帧未计入正式比较。

## 1　核对来源与诊断

- [Jakhar、Guan、Hassanzadeh，arXiv:2509.20365v3](https://arxiv.org/pdf/2509.20365v3)，式 (4)、(5)，图 2 与图 4。[同版本源码包](https://arxiv.org/src/2509.20365v3)的 `anc/PRL_GM_SI.pdf` 提供式 (1)–(3) 与表 S1。主文报告每例 100 训练帧、20 测试帧。图 2 的跨例平均 $P_\tau$ 比为 0.62 和 0.78。由图中向量柱高读出 NGM4、NGM6 的平均 $P_\tau$ Pearson 约为 0.789 和 0.813，精度受图形舍入限制。可用 [digitize.py](digitize.py) 和 Poppler 重读。表 S1 分例 $P_\tau$ 比依次为 (0.60, 0.59, 0.69, 0.58) 与 (0.75, 0.74, 0.85, 0.74)，$P_Z$ 比依次为 (0.97, 0.99, 1.00, 0.99) 与 (0.97, 0.99, 0.99, 0.99)。不能据此反推更多有效数字。
- [作者 MATLAB](https://github.com/jakharkaran/EqsDiscovery_2DTurbulence/tree/0e26edc907a86a10e2617c9d4e31d79ee5788f4f) 的 `scripts/filtering_2D_FHIT.m`、`eqsdiscovery/filter2D_2D_FHIT.m`、`spectralCoarse_square_2D.m` 与能量、拟涡能转移函数。作者仓库主要配套较早工作，此处将其明确的滤波与粗化规则作为复核约定。没有把它称作完整的图 2 生成代码。
- [Zenodo 17173020](https://doi.org/10.5281/zenodo.17173020)。使用 v7.3 MAT 的 Omega。数据说明的顺序为 [Time,Y,X]，h5py 读取为 [X,Y,Time]，取帧后转置为 [Y,X]。K1 的 slnWorDNS 已为 [Y,X]。把空间轴互换而不按伪标量变换涡量会颠倒转移符号，比值和相关都可能看不出来。
- $[0,2\pi]^2$，Case 1、2 的 LES 边长 $N=128$，Case 3、4 为 512。$\Delta=4\pi/N$，$g=\exp(-\Delta^2|k|^2/24)$。只保留 $\max(|k_x|,|k_y|)<N/2$，粗 Nyquist 行列均为零。DNS 原网格求乘积，NGM 在原粗网格作点乘。由 $\psi_k=\omega_k/|k|^2$ 求 $U=u+iv=(\partial_y-i\partial_x)\psi$，速度零模为零，Nyquist 一阶导数遵循 MATLAB 取实部规则。

用 $G$ 表示滤波、方形截断及返回粗网格。$T=G(U^2)-(GU)^2=\tau_{11}-\tau_{22}+2i\tau_{12}$，$Z=G(U\omega)-(GU)(G\omega)$。令 $S=(\partial_x+i\partial_y)GU$，$H=(\partial_x+i\partial_y)G\omega$。则

$$
P_\tau=-\tfrac12\Re(T^*S),\qquad P_Z=-\Re(Z^*H).
$$

拟涡能使用 MATLAB 负号。补充材料式 (2) 的正号同时改变参考和预测的方向，域平均比不变。额外报告 $-\tfrac12\Re[T^*(-\Delta_{xy})S]$ 的域平均比 `ratio_Zcurl`，其中 $\Delta_{xy}$ 是 Laplace 算子。它与涡量通量口径在连续无混叠且应力与通量相容时域均值一致。离散乘积会造成差异。对 NGM4 和 NGM6 以 $m=2,3$ 分别代入

$$
B_m(f,l)=\sum_{j=1}^m\frac{(\Delta^2/12)^j}{j!}
\sum_{a=0}^j{j\choose a}
(\partial_x^a\partial_y^{j-a}f)(\partial_x^a\partial_y^{j-a}l)
$$

得到 $T=B_m(GU,GU)$ 和 $Z=B_m(GU,G\omega)$。NGM2 的点态能量转移理论为零，相关系数保留 NaN。每帧计算空间中心化 Pearson，再等权平均。$R_P,R_Z$ 以域均值之和相除，另列 `mean_ratio_P` 等作为各帧比的平均。相对均方根误差 `rel_P` 为每帧 $\|P-P_{\rm FDNS}\|_2/\|P_{\rm FDNS}\|_2$ 的均值。

## 2　训练集开发核对

[逐帧](data/Case1-train.csv)和[汇总](data/Case1-train-summary.csv)仅含 Case 1 前五帧。**[K1](data/K1.csv) 与训练第 5 帧逐点完全相同**，换轴后原始小端双精度字节 SHA-256 均为 `b964aa759d6b8fc52e5e51608eaf351c54c3c570239dcd72fafb99d58592429b`。没有把它当成第 6 帧。作为方向核对，首帧 FDNS 的域均值为 $-5.4909942595\times10^{-4}$ 与 $+0.8868364728$。

| 模型 | $P_\tau$ Pearson | $R_P$ | 逐帧 $R_P$ 平均 | $R_Z$ | 相对均方根误差 |
|---|---:|---:|---:|---:|---:|
| FDNS 自比 | 1 | 1 | 1 | 1 | 0 |
| NGM4 | 0.728124 | 0.608936 | 0.612951 | 0.990014 | 0.682912 |
| NGM6 | 0.753745 | 0.767176 | 0.770418 | 0.989186 | 0.648413 |
| LL | 0.863078 | 0.868809 | 0.871258 | 0.988023 | 0.495124 |
| 试算候选 | 0.905802 | 0.874911 | 0.877278 | 0.992836 | 0.417940 |

**试算候选**是在基线复算之后收到的开发公式。采用 $m=1.5N,p=1.5,\lambda=0.25,b=1.2,c=4$，只生成一次高模。先将可见的 $w=\widehat{G\omega}/g$ 补零，令 $d=(2|k|/N)^p$，$D=(ik_x,ik_y)/|k|$，零模置零。按下式生成 $z$，只保留满足 $1\le2\|k\|_\infty/N<b$ 的模。

$$
A=\mathcal F^{-1}(Ddw),\quad r=|A|^2,\quad
B=A\,r/(r+\lambda\langle r\rangle),\quad z=c d^{-1}D^*\widehat B .
$$

在 $m$ 网格从 $w+z$ 求速度、作乘积、再施加 $G$。LL 仅使用 $w$。独立算法把两个实通道打包为一个复通道，再取 Hermitian 部分，并用直接双通道在测试中核对。没有使用细场信息构造高模。

**混叠对照**　对 K1 固定 $w,z$，只把末次乘积的网格从 192 改为 224、256。若乘数方形带宽为 $bN/2$，要保护最终 $N/2$ 内部的模，足够条件为 $m\ge(b+1/2)N$。LL 的 $m=192$ 足够。试算候选的 $m=192$ 未达这一条件，与 256 相比局部 $P_\tau$ 场的相对差为 0.00120，相关由 0.909418 变为 0.909436。224 与 256 的相对差低于 $8\times10^{-13}$。这项[加密对照](data/K1-alias.csv)仅检查末次乘积，没有消除生成 $B$ 时的非多项式采样误差。

## 3　复现

依赖 Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1、h5py 3.16.0、pytest 9.2.0。设 `AUTH` 为作者仓库根目录，`DNS` 为解包后含 `Case1-train.mat` 的数据目录，`PAPER` 为主文 PDF。在本目录运行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python measure.py "$AUTH/data/2D_FHIT/K1/DNS.mat" K1 --trial
python measure.py "$DNS" train --cases 1 --count 5 --trial
python check_alias.py "$AUTH/data/2D_FHIT/K1/DNS.mat"
python digitize.py "$PAPER"
python -m pytest -p no:cacheprovider -q test_audit.py
```

原文件 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| arXiv 主文 | `c0e5aceb9dfeeba6c060cb56084cdd304a17affcdfa1ac3067f8f6533535fc3a` |
| 补充 PDF | `74384f070cbfba26749e07c4e849224a7505f5710ca4b4ddc948ca8cf96c915b` |
| 作者 K1 | `9b1e6e6e4bae4afe981a96bc5df98970d3bd45c17104a3bf718732dd1bc0cd83` |
| Case1-train.mat | `36bf3ba9c87ac50cca1f636beaa4b19a23a4db6581c52004f904c87e217e6383` |

## 4　后续预选方案 · 两个训练案例的独立比对

[预选模型](preselected.py) 在上一节的开发核对后收到，另取 Case 1、3 训练集各前 2 帧作对照。Case 1 两帧已经包含在上面的五帧里。这项预选核对在正式测试前完成。Case 3 训练文件 SHA-256 为 `fd91426ba8241866bf861331e6a6c12c0137619bb5bfe05a703b1eb30de8094a`。

符号 $K=N/2$，$t=|k|/K$，$\kappa=\|k\|_\infty/K$，$D=ik/|k|$，零频取零。主模型在 $m=25N/16$ 上用可见反滤涡量 $w$ 生成

$$
A=\mathcal F^{-1}(D t^{3/2} w),\quad r=|A|^2,\quad
a=\frac{\langle r\rangle/16}{r+\langle r\rangle/16},\quad
z=\frac{1.5}{\langle a^2\rangle}t^{-3/2}D\cdot\widehat{A a}
\;\mathbf1_{1\le\kappa<17/16}.
$$

最后的 $D$ 仍为正号，无共轭。零场取 $z=0$。总通量取 $w+z$ 的乘积与 $v=t^{5/2}w$ 的乘积乘 $\mu$ 之和。这里既算复速度平方也算复速度与涡量乘积。$e_k=|w_k|^2/q$，两侧频谱都计入。$B_j$ 为 $j/8\le\kappa<(j+1)/8$ 上 $e_k$ 的和，$M=\sum e_kt^5$。训练阶段已将原先的分支公式改为使用有下限的分母。$M=0$ 时取 $\mu=0$，否则

$$
\mu=\min\left(0.75,\frac{1.75(B_7/M)^2}{\max((B_6-B_7)/M,1/64)}\right).
$$

这避免了原分支在 $M>0$ 而 $B_6,B_7$ 同时趋于零时不连续。下面四帧均未达到分母下限，换式只改变数值舍入。$M=0$ 专门处理，小振幅时不能从该式推出 $\mu$ 本身连续。

先对涡量总通量截断且不乘 $g$，取负散度为 $R$。在相同的反滤波坐标计算 $E=\langle\psi,R\rangle$、$Z=\langle w,R\rangle$。令 $\rho=\kappa^4$，$A_0=\sum\rho|w|^2$，$B_0=\sum q\rho|w|^2$，$L=4K^2$。$B_0>0$ 时取

$$
\nu=\max\{0,Z/B_0,(LE-Z)/(LA_0-B_0)\},
$$

否则取零。对滤后的总通量，速度应力减 $2\nu\rho S_{ij}$，涡量通量减 $\nu\rho\nabla\bar\omega$，各项在频域实现。最后扣掉粗网格同点乘积。$Z'=Z-\nu B_0\le0$，$LE'-Z'\le0$，$E'=E-\nu A_0$。这些量取自主模型完整右端，和表中由物理域 SGS 项求出的转移比是不同观测量。

轻量版 `compact` 在 LL 中将补零边长改为 $9N/8$，两处 $g$ 都换成 $g/\sqrt{1+\min(1,t^2)/8}$。其他输入和粗网格同点乘积保持不变。主模型 `band` 的末次乘积满足 $m\ge(17/16+1/2)N$，可保护输出低模，轻量版不满足 LL 的 $3N/2$ 充分条件。

| 训练切片 | 模型 | $P_\tau$ Pearson | $R_P$ | $R_Z$ | 相对均方根误差 |
|---|---|---:|---:|---:|---:|
| [Case 1](data/precheck/Case1-train-summary.csv) | NGM4 | 0.742043 | 0.624101 | 0.989456 | 0.669720 |
| | NGM6 | 0.763821 | 0.781941 | 0.988637 | 0.637673 |
| | LL | 0.871210 | 0.885232 | 0.987500 | 0.481062 |
| | 轻量版 | 0.869270 | 0.969716 | 1.023204 | 0.482551 |
| | 主模型 | 0.913187 | 0.998963 | 1.005676 | 0.397038 |
| [Case 3](data/precheck/Case3-train-summary.csv) | NGM4 | 0.864932 | 0.690160 | 0.993877 | 0.504132 |
| | NGM6 | 0.888110 | 0.853028 | 0.992666 | 0.454953 |
| | LL | 0.934679 | 0.943061 | 0.991126 | 0.348503 |
| | 轻量版 | 0.930991 | 1.031284 | 1.027239 | 0.359219 |
| | 主模型 | 0.957946 | 0.999091 | 0.998035 | 0.280277 |

两例中轻量版的局部相关和相对误差均略逊于 LL，拟涡能转移比偏差也更大。主模型在这两组训练切片的相关更高，能量域均值比更接近 1。两例 [Case 1](data/precheck/Case1-train-coefficients.csv)、[Case 3](data/precheck/Case3-train-coefficients.csv) 共 4 帧均为 $\nu>0$，$Z'<0$，$|LE'-Z'|\le4.45\times10^{-16}$。测试使用双实通道和实张量分别重算，另检验零场、频带边界分支及主模型速度应力旋度与涡量通量散度的一致性。

```bash
python precheck.py "$DNS"
python -m pytest -p no:cacheprovider -q test_audit.py test_preselected.py
```

## 5　快速方案与补零对照 · 仍用上述 4 帧

`compact10` 和 `tight` 只把 `compact` 的补零边长改为 $5N/4$ 与 $35N/32$。定义 $g_c=g/\sqrt{1+\min(1,t^2)/8}$，在临时网格 $m$ 上生成快速补偿。$w$ 来自原高斯 $g$ 的反滤波，$w_c$ 来自 $g_c$ 的反滤波。用周期索引 $[y,x]$ 定义

$$
(Lu)_1=\frac{u_{y-1,x-1}-u_{y,x}}{\sqrt2},\qquad
(Lu)_2=\frac{u_{y-1,x}-u_{y,x-1}}{\sqrt2},
$$

$$
j^2=2\big(1-\cos(2\pi k_x/m)\cos(2\pi k_y/m)\big),\qquad
A=L\mathcal F^{-1}(t^{3/2}w/j).
$$

沿用上节 $a$ 的定义。只在 $1\le\kappa<17/16$ 上取

$$
z=-\frac{1.25}{\langle a^2\rangle\,j\,t^{3/2}}\mathcal F[L^*(aA)].
$$

零模和棋盘格模均有 $j=0$，明确置零。若 $A=0$ 则 $z=0$。用 $w_c+z$ 在 $m$ 网格求两类乘积，截断后乘 $g_c$，再扣粗网格同点乘积。这里没有 $\mu$ 协方差项或 $\nu$ 阻尼修正。`patch` 取 $m=35N/32$，`patch9` 取 $m=9N/8$。上述补零均小于保证乘积在目标低模无混叠的充分网格大小。

| 模型 | Case 1 Pearson | Case 1 $R_P$ | Case 1 $R_Z$ | Case 3 Pearson | Case 3 $R_P$ | Case 3 $R_Z$ |
|---|---:|---:|---:|---:|---:|---:|
| compact10 | 0.873005 | 0.970041 | 1.023478 | 0.936301 | 1.031360 | 1.027300 |
| tight | 0.865926 | 0.969945 | 1.023481 | 0.927160 | 1.031318 | 1.027281 |
| patch | 0.896226 | 0.974153 | 1.029183 | 0.941782 | 1.034922 | 1.031063 |
| patch9 | 0.903453 | 0.973415 | 1.028189 | 0.947611 | 1.035036 | 1.031048 |

同一补零宽度下，`patch` 与 `patch9` 均提高两例的局部相关，两例的拟涡能比却均进一步偏离 1，Case 3 的能量比也更远。不能仅凭这批训练帧判断泛化或速度优势。第 4 节命令会一并重算本节。[测试](test_preselected.py)另以完整频域差分符号交叉核对两通道、伴随、实张量与涡量通量，并检验分母下限、零场、棋盘格零模。两例共 4 帧、全模型独立复核的整次执行耗时约 19 秒，峰值常驻内存约 402 MiB，含读取压缩的 HDF5 文件。
