# 全域均方应变的 Jansen–Held 对照

这里给出 Guan 等论文中 JH-Smagorinsky（JHS）与 JH-Leith（JHL）的双精度半谱移植。**近似工况 Case 1.2 的对照取 JHS 的 \(C=0.22\)，JHL 的 \(C=0.32\)，均取 \(B=0.95\)。** 现有项目的 `jh` 是经典谱估算的 JHL，默认 \(A=2\) 时 \(N=64\) 对应 \(C=0.3357674\)。这三项需要分开标记。这里没有使用真实场、预测、成绩、实际计时或 GPU。

## 1. 直接实施

设 \(N=2K\)，域长 \(2\pi\)，\(\Delta=2\pi/N=\pi/K\)。状态 \(W\) 为涡量按网格面积归一化的 `rfft2`，顺序 `[ky,kx]`。项目保留 \(0<\|k\|_\infty<K\)，均值和两条 Nyquist 轴置零。设 \(q=|k|^2\)，半平面权 \(m=1+\mathbf 1_{k_x>0}\) 用在有效模上，定义

\[
 M_j=\sum_{\rm kept} m\,q^j|W|^2,\qquad
 E=M_{-1}/2,\qquad Z=M_0/2.
\]

给定当前显式阶段的状态，计算两个实标量

\[
 \lambda_S=(C_{\rm JHS}\Delta)^4\sqrt{M_0},\qquad
 \lambda_L=(C_{\rm JHL}\Delta)^6\sqrt{M_2},\qquad
 \gamma=B\,M_1/M_0 .
\]

二选一取 \(\lambda\)，零态设 \(\lambda=\gamma=0\)。在涡量时间右侧加入

\[
 R_k=\lambda\,q\,(\gamma-q)\,W_k .
\]

`strain.Closure("JHS",.22).coefficients(w)` 返回 `(lambda,gamma)`，`.rhs(w)` 返回 \(R\)。`Closure.from_A(N,"JHL",2.)` 对应原公式。用其他 \(N\) 需重建 `from_A` 系数。CPU 参考为便于诊断同时计算三个矩，生产 JHS 只需 \(M_0,M_1\)。

- 在 `../../edge/response.cu` 的 `tuned_jh` 等价位置，JHS 预存 `scale=(C*2*pi/N)**4`，后用 `lambda=scale*sqrt(t[0])` 和 `gamma=t[0]>0 ? B*t[1]/t[0] : 0`。JHL 用 `scale=(C*2*pi/N)**6` 和 `sqrt(t[2])`。原 JHL 函数另除 \(K^6(1-.95/\ln K)\)，切换到直接 \(C\) 接口须去掉该除数。`../../climate/cuda/operators.cu` 有独立的旧版默认系数分支。
- `../../transport/propagate.py` 的 `Four.bracket` 传当前 `field`，包括所有起步 RK 子阶段。不能在整步内冻结两个矩。`../../transport/lowcost.cu` 的 `clock_step` 已有正确的符号和 \(q\)，保留 `code==JH` 及未加高斯的状态约定。
- 项目观测乘子为 \(G_k=\exp[-q(4\pi/N)^2/24]\)。从观测输入在可见带上取 \(W=W_{\rm obs}/G\)，输出再乘 \(G\)。若输入已是锐截断涡量就不用反滤。闭合不额外乘 \(G\)，也不用两倍网格宽或补零网格间距当 \(\Delta\)。

## 2. 出处、符号与适用性

核对了 [arXiv 2409.04985v2 第 6 页式 (3)](https://arxiv.org/pdf/2409.04985v2#page=6)、[正式版 Phys. Rev. Research 8, 023215，表 I 与式 (1)–(3)](https://journals.aps.org/prresearch/pdf/10.1103/mnbm-3g56#page=3) 及 [Caltech 正式版存档](https://authors.library.caltech.edu/records/avera-s5s35)。正式版于 2026 年 5 月 27 日发表。上述闭合结构和 Case 1.2 系数在这两版一致。[补充材料 §I，第 43–46 行](https://journals.aps.org/prresearch/supplemental/10.1103/mnbm-3g56/PRR_Final_SM.pdf#page=2) 明确每个方向按 \(\pi/\Delta\) 锐截断。补充材料没有逐一规定边界模的处置，这里采用项目的严格内点。主文第 4 页指出换成高斯或盒式滤波会影响常数。没有在式 (3) 中找到第二套预滤系数、试验滤波尺度或 Germano 运算。

[正式版表 I、表 II、§III A–B](https://doi.org/10.1103/mnbm-3g56) 的 EKI 以动能谱为学习目标。Case 1.2 的 \(N_{\rm DNS}=1024,N_{\rm LES}=64, Re=20000, k_f=4,\beta=0\)，拖曳 0.1，两轴强迫 \(-4(\cos4x+\cos4y)\)。该组 JHS 的 \(C,B\) 后验标准差约 0.010、0.010，JHL 为 0.0095、0.010。文中给出跨案近似 \(C_{\rm JHS}\simeq0.215,C_{\rm JHL}\simeq0.32,B\simeq0.95\)，并报告若干工况包括 1.2 的全域正向能量转移仍被低估。项目 KF 的黏性为 0.001，且只有一个强迫轴。项目 Case 1 的黏性为 \(1/20000\)，也只有一个强迫轴，常用 \(N=128\)。这里的 EKI 值属于公开系数迁移，不能据此认定其在本项目最优。后续半解析文章未提供可以据为更强 KF64 基准的 JHS 拟合。

按 \(\nabla^2\psi=-\omega\)，取 \(u=\psi_y,v=-\psi_x\)，\(S_{ij}=(\partial_i u_j+\partial_j u_i)/2\)。不可压且周期时分部积分得

\[
 \langle\mathcal S^2\rangle=2\langle S:S\rangle
 =\langle|\nabla {\bf u}|^2\rangle+\langle\partial_i u_j\,\partial_j u_i\rangle
 =\langle\omega^2\rangle=M_0 .
\]

交叉项积分为零。等价地，\(\mathcal S^2=4(S_{xx}^2+S_{xy}^2)\)。[Guan 与 Hassanzadeh，JFM 1043 R5，式 (3.15)](https://doi.org/10.1017/jfm.2026.12056) 给出 \(2\int k^2 E(k)\,dk\)，[作者 MATLAB 应变计算](https://github.com/envfluids/2D-DDP/blob/main/smag_sgs_calc.m#L1-L12) 也支持此规范。该 MATLAB 文件仅作范数核对。两模型的 \(\nu_e=\lambda\) 均为空间常数和时间函数。JHS、JHL 都是**四阶**双调和耗散加**二阶**反扩散，JHL 的六次幂来自 \(\sqrt{\langle(\nabla^2\omega)^2\rangle}=\sqrt{M_2}\) 的量纲。普通 Smag、Leith 系数不适用。

论文把 \(\Pi=\nabla^2(\lambda\nabla^2\omega)+\nu_b\nabla^2\omega\) 从时间右侧减去。由于 \(\langle\psi\nabla^2\omega\rangle=-M_0\) 而 \(\langle\psi\nabla^2(\lambda\nabla^2\omega)\rangle=\lambda M_1\)，有 \(\nu_b=\lambda\gamma\ge0\)。写到时间右侧的等效二阶涡黏为 \(-\nu_b\)。故 \(q<\gamma\) 的模可增能，\(q>\gamma\) 的模受耗散。按文中正向转移取正值，

\[
 D_E=\langle\psi\Pi\rangle=-\dot E_{\rm JH}=\lambda(1-B)M_1,\qquad
 D_Z=\langle\omega\Pi\rangle=-\dot Z_{\rm JH}
 =\lambda(M_2-BM_1^2/M_0).
\]

\(B\) 是返还的双调和能量耗散比例。\(0\le B\le1\) 时由 \(M_1^2\le M_0M_2\) 得 \(D_Z\ge\lambda(1-B)M_2\)。\(B=1\) 时能量守恒，单一半径的整个 JH 项为零。此证明针对瞬时半离散的原场。

## 3. 如何比较 A

[PRR 式 (8)](https://doi.org/10.1103/mnbm-3g56) 和 [JFM §3.1 式 (3.13)](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/semianalytical-eddyviscosity-and-backscattering-closures-for-2d-geophysical-turbulence/669AE5B997FFFB5C66979DFEDF9253A9) 只给这里的 JHL。以下 JHS 关系为本目录按相同谱假设推算。以经典角积分谱 \(\widehat E(k)=A\eta^{2/3} k^{-3}\) 和连续截止 \(K\) 为近似，取最低波数 1，忽略 \(M_1,M_2\) 的下限修正，有

\[
 (M_0,M_1,M_2)\simeq A\eta^{2/3}(2\ln K,\ K^2,\ K^4/2).
\]
将 \(D_Z=\eta\) 代回，写 \(s=1-B/\ln K>0\)，有
\[
 C_{\rm JHL}=\frac{(A/2)^{-1/4}}{\pi s^{1/6}},\qquad
 C_{\rm JHS}=\frac{(A/2)^{-3/8}}{\pi(2\sqrt{\ln K}\,s)^{1/4}} .
\]
因此直接使用
\[
 \lambda_L=\frac{(2/A)^{3/2}\sqrt{M_2}}{K^6s},\qquad
 \lambda_S=\frac{(2/A)^{3/2}\sqrt{M_0}}{2K^4\sqrt{\ln K}\,s}.
\]

在这组假设下 \(C_{\rm JHS}^4=\pi^2 C_{\rm JHL}^6/(2\sqrt{\ln K})\)。同 \(A\) 表示同一假想谱下匹配拟涡能通量。对任意实际状态，固定 \(B\) 时 \(\lambda_S/\lambda_L=C_{\rm JHS}^4\sqrt{M_0/M_2}/(C_{\rm JHL}^6\Delta^2)\)。这两个说法不能互换。取 \(K=32\)、两套 EKI 系数，分别只含 \((1,0)\) 或 \((31,0)\) 的实场，对应比值为 226.36 和 0.23554。不存在对所有状态都使两模型相等的常数换算。若只要随 \(A\) 复现相同的强度倍数，可相对指定锚点取 \(C_S(A)=C_S(A_0)(A_0/A)^{3/8}\)，\(C_L(A)=C_L(A_0)(A_0/A)^{1/4}\)。须公布锚点。

[JFM §3.2 式 (3.17)–(3.22)](https://doi.org/10.1017/jfm.2026.12056) 改用 \(A' \eta^{2/3} k^{-3}[\ln(k/k_f)]^{-1/3}\) 及另拟的 \(A'\)。令 \(l=\ln(K/k_f)>0,\ \rho=1-2B/(3l)>0\)。对应首项矩为 \(A'\eta^{2/3}l^{-1/3}(3l,K^2,K^4/2)\)，得论文 JHL 和本目录 JHS 外推

\[
 C'_{\rm JHL}=\pi^{-1}(A'/2)^{-1/4}l^{1/12}\rho^{-1/6},
 \qquad C'_{\rm JHS}=\pi^{-1}\big[(\sqrt3/2)(A')^{3/2}\rho\big]^{-1/4}.
\]

[PRR 表 I](https://journals.aps.org/prresearch/pdf/10.1103/mnbm-3g56#page=3) 的 Case 1.2 与 [JFM 对应作者版表 1](https://arxiv.org/pdf/2504.09670#page=8) 的谱振幅有差异。后表中的普通 \(C_S\) 不等于 \(C_{\rm JHS}\)。下表用公开的舍入振幅直接代入，\(K=32,k_f=4,B=.95\)，`choices.csv` 另含敏感性取值。

|口径|谱振幅|JHS|JHL|
|---|---:|---:|---:|
|PRR EKI 实际学习值|不依赖代入|0.220000|0.320000|
|PRR 经典谱|1.87|0.254593|0.341457|
|项目现有经典谱默认|2|0.248257|0.335767|
|经典谱敏感性取值|1.63|0.268051|0.353386|
|JFM 经典谱|2.1|0.243756|0.331697|
|JFM 对数谱|2.2（\(A'\)）|0.268841|0.350985|
|方形格点全带假设|1.87|0.219392|0.300827|
|方形格点仅 \(\lVert k\rVert_2\ge5\)|1.87|0.258237|0.316914|

表中 JHS 只有第一行是作者 EKI 实际值。按经典谱反解，\(C_{\rm JHS}=.22,.215\) 对应的等效 \(A\) 分别为 2.760398、2.934920，\(C_{\rm JHL}=.32\) 对应 2.424288。这些数仅为强度的参数化，不能解释为观测得到的谱振幅。

方形格点两行是局部诊断。取 \(\eta=1\)，给每个保留的有符号波数功率 \(A/(\pi q)\)，因为在半径 \(k\) 处用 \(2\pi k\,dk\) 估算格点个数时，其能量壳密度为 \(A k^{-3}\)。在实际方形模集直接求和。计 \(D=M_2-BM_1^2/M_0\)，由 \(D_Z=1\) 得
\[
 C_{\rm JHS}=\Delta^{-1}(D\sqrt{M_0})^{-1/4},\quad
 C_{\rm JHL}=\Delta^{-1}(D\sqrt{M_2})^{-1/6}.
\]
第一种计入全部低波数，第二种只计入半径至少 \(k_f+1\) 的模。两者差别说明全带 JHS 接近 0.22 对低波数假设敏感。两类连续近似都没有解决有限截止、强迫附近偏差、各向异性与高黏性问题。

如果另有预先允许的训练状态 \(t\)，可在**相同固定状态**和固定 \(B\) 上匹配平均正向拟涡能耗散 \(T>0\)。令 \(D_t=M_{2,t}-BM_{1,t}^2/M_{0,t}\)，零态取零。则
\[
 C_{\rm JHS}=\Delta^{-1}\left(\frac{T}{\operatorname{mean}_t\sqrt{M_{0,t}}D_t}\right)^{1/4},
\quad C_{\rm JHL}=\Delta^{-1}\left(\frac{T}{\operatorname{mean}_t\sqrt{M_{2,t}}D_t}\right)^{1/6}.
\]
分母须为正。`match_enstrophy` 实现此换算，`mean_split` 可从相同矩返回平均损耗和分裂参数。一个常数一般不能再同步匹配平均能量耗散，且本式对自由推进后的新分布不保证配平。

## 4. 时间分裂、保护与开销

以下匹配 `../../transport/law.py` 的 `mapping="clock"`，`../../transport/lowcost.cu` 的积分因子、转置历史和投影，以及 `../../deviator/engine.py` 的应力版雅可比。

1. 物理域设 \(u=\psi_y,v=-\psi_x\)，两次实逆变换生成速度，两次实正变换生成应力。用 \(3K\) 补零网格，得到
   \[
     J=(k_x^2-k_y^2)\widehat{uv}-k_xk_y\widehat{u^2-v^2}.
   \]
   三个内点分量和绝对值至多 \(3(K-1)<3K\)，截回内点时无混叠。JH 只增加一次全域逐轨矩归约和已有逐模核中的乘加。JHS 可比 JHL 少累计一个矩。两者每次显式求值均用 **4 次** \(3N/2\) 实 FFT，旧式三乘积实现为 5 次。每个固定步长段 \(s\) 步，前三步四级 RK4 启动，随后 `wide4`，计 \(4(s+3\min(s,3))\) 次实变换。重启须另计起步。归约、保护、访存和启动成本仍需实测，FFT 数不能代替时间。
2. 定义 \(r=[1+(q(h/\mathrm{cap})^2)^8]^{-1/16}\)，禁用时 \(r=1\)。静态 \(d(q)\ge-.05\)。令
   \[
    L=r(.1+\nu q+d),\quad V(W)=r[J(W)+R(W)+dW],\quad
    \dot W=-LW+rF+V(W).
   \]
   \(F\) 为项目单轴强迫，波数 \(\pm4\) 的全谱系数均为 \(-2\)。线性部分精确步进为
   \(e^{-hL}W-\operatorname{expm1}(-hL)\,rF/L\)。\(d\) 在半离散方程精确相消，有限步会影响误差和稳定性。对比时可共同保留旧 JHL 的 \(d\)，或按相同授权训练规则各取
   \(d=\max[-.05,\bar\lambda q(q-\bar\gamma)]\)，
   \(\bar\lambda=\operatorname{mean}_t\lambda_t\)，
   \(\bar\gamma=\sum_t\lambda_t\gamma_t/\sum_t\lambda_t\)（零分母取零）。后者沿用 `../../transport/profile_fit.py` 的预条件思路，须记录计算开销和参数。只改线性端而遗漏显式加回会改变模型。
3. 加权范数 \(H_j^2=\sum m q^j|W|^2/r\)，\(j=-1,0\)。平流恒等式和 JH 耗散约束在此范数下成立，因为求导时 \(1/r\) 抵消全 RHS 的 \(r\)。Cauchy 不等式给出
   \[
   H'_j\le-\delta H_j+4^j\Vert\sqrt r F\Vert_2,\qquad
   \delta=\min_{\rm kept} r(.1+\nu q).
   \]
   取 \(H_j\) 下一步上界为 \(e^{-\delta h}H_j + 4^j(1-e^{-\delta h})\Vert \sqrt r F\Vert_2/\delta\)。两项共同决定至多为 1 的径向收缩比。\(d\) 不进入 \(\delta\)。该保护用于时间离散超界的处理。每一步收缩后，三个转置历史都要加回相应的 \(c_i(W_{\rm accepted}-W_{\rm trial})\)。
4. **反例**。取 \(W_{0,1}=W_{0,31}=1/2\)，其余半谱为零，\(N=64,B=.95\)，两个半径的功率各 0.5。此时 \(\gamma=456.95\)，原场单独的 JH 贡献 \(\dot E/\lambda=-24.05\)。同一项映至输出 \(GW\) 的能量变化率除以 \(\lambda\) 变为 \(+215.7470\)。单独加入时钟 \(h=.01,\mathrm{cap}=.14\) 后，不加权的原场变化率除以 \(\lambda\) 为 \(+114.1573\)。这两种量都不能套用原场净耗散结论。本目录不把加权结论延伸到其他时间映射。

## 5. 复验

进入本目录，单核 CPU 执行。可将 `7` 换成系统允许的空闲 CPU。

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/tmp/gp-cfd.0hloznch/env/bin/python
nice -n 15 taskset -c 7 "$py" -B verify.py
nice -n 15 taskset -c 7 "$py" -B verify.py --table
```

- `checks.txt` 保存上述合成核验，`choices.csv` 保存纯解析和离散假想谱的系数。`verify.py` 以独立全复谱求导、物理空间二次拉普拉斯操作和式 (3) 原比值核验半谱闭合，覆盖 \(N=10,12,16,32,64,128\)，\(B=0,.95,1\)，含零态和单壳。小网格另枚举有序三模，检查应力雅可比。矩与 RHS 采用最大绝对差除以参考最大绝对值，转移误差按未扣回注的双调和量归一。平流守恒列为绝对值。
- 本机 NumPy 2.5.5 上，RHS 最大相对差 \(9.96\times10^{-15}\) 以下，物理能量和拟涡能的归一误差分别小于 \(5.41\times10^{-14}\) 和 \(7.88\times10^{-15}\)，平流逐模与有序三模差小于 \(1.96\times10^{-15}\)。
- `clock.py` 在 64 方格上比较两个强迫轴及各自的黏性、开启和关闭时钟、自然收缩和每步强制收缩至多 0.97，均为 12 步合成代数检查。静态移项相消差小于 \(2.23\times10^{-16}\)，直接历史与转置历史逐步观测最大相对差小于 \(1.01\times10^{-13}\)。强制收缩仅用于检验历史更新。此 CPU 参考不含正式轨道读写、跨段恢复、输出时刻的失败判决或 GPU 实测。
- 另用 \(N=16\) 的受迫单壳解析解独立检验时间阶数。仅 \(W_{\pm4,0}=-s(t)\) 非零，\(s(0)=4\)，关闭时钟缩放，取静态 \(d=.13\)。平流恒零且 \(s'=2-a s-b s^2\)，\(a=.1+.001q,\ q=16\)，\(b=(1-B)\sqrt{2}q^2\) 乘以 JHS 的 \((C\Delta)^4\) 或 JHL 的 \(q(C\Delta)^6\)。设平衡根 \(s_+,s_-\)，则 \((s-s_+)/(s-s_-)\) 按 \(\exp[-t\sqrt{a^2+8b}]\) 衰减。到 \(t=2\) 使用 20、40、80、160 步，均未触发保护。JHS 误差从 \(2.12\times10^{-7}\) 降至 \(5.45\times10^{-11}\)，JHL 从 \(2.06\times10^{-7}\) 降至 \(5.30\times10^{-11}\)，观测阶均在 3.96 至 3.99。此例验证非恒定 \(\lambda\) 与线性分裂的组合，不提供多模长时间稳定保证。
