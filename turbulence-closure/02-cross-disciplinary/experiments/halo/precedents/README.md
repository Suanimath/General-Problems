# 演化一个不可见外层，哪些是已有方法

2026-12-26。仅查阅公开论文、代码及本项目登记材料。下文的外层按方形波数截断定义，评分的动能谱按圆壳分箱，二者不能互换。

## 1　先和扩大截断的 Galerkin 比

令 $P$ 取 $0<\|k\|_\infty<32$，$Q$ 取所选的 $\|k\|_\infty=32$，$S=P+Q$。去均值后，$P$ 有 $63^2-1=3968$ 个实自由度。完整外层增加 256 个，奇切向外层增加 128 个，总数分别为 **4224 和 4096**。实场的 ±32 对不应当作原 64 点格上同一个 Nyquist 槽。用带内可逆的高斯乘子 $g$ 表示观测时，可令 $W_0=g^{-1}\bar\omega_0+\phi(\bar\omega_0)$，其中 $\phi$ 仅在 $Q$ 非零，输出 $gPW$。

若两带都按同一物理方程、精确二次投影推进，

$$
\dot W=S[-u(W)\cdot\nabla W+f]-(0.001|k|^2+0.1)W ,
$$

则完整外层就是 **65×65 个 Fourier 槽的 Galerkin 截断**，稀疏外层也是指定子空间上的 Galerkin。用同一帧推导外层只改变初始状态。消去外层后可见变量带记忆，扩展系统仍是有限维常微分方程。逐模校准的额外衰减对应谱耗散模型。若还对不同相互作用施加不同权重或时间缩放，应另外写出相对上式的差项，不能直接继承动能和拟涡能守恒。

**最有判别力的对照**是在同一 $S$、时间公式、保护、步长和输出算子下交叉开关外层初始化（零或 $\phi$）和额外校准（无或有），并保留原 $P$ 版本。另以已参评的 JH 在同一 $S$ 上重做，明列截止波数约定。按实际全部状态、边补偿、变换和同步时间计费。这样才能区分增加自由度、先验初始化和耗散校准。

## 2　最接近的先例

| 原文 | 与这套方法的交集和界限 |
|---|---|
| [Debussche、Dubois 与 Temam，多尺度非线性 Galerkin](https://doi.org/10.1007/BF00312446)，[NASA 全文 §2](https://ntrs.nasa.gov/api/citations/19940021996/downloads/19940021996.pdf) | 二维周期流中分开大小涡，动态调整分界，并短时冻结高模和耦合项。简单扩大 Galerkin 支撑并不自动具备这种多层算法。 |
| [Hughes 等，谱变分多尺度 LES，式 25–26](https://math.umd.edu/~tadmor/references/files/Huges%20et%20al%20LES%20Phys%20Fluids01.pdf#page=3)，[DOI](https://doi.org/10.1063/1.1332391) | 同时演化两组可计算模态，在小尺度方程加入涡黏性。与仅对外层耗散的结构最接近。原例为三维均匀湍流，小尺度范围与模型不同。 |
| [Domaradzki 与 Saiki，1997](https://doi.org/10.1063/1.869334)，[Laval 等，2004，§3](https://lmfl.cnrs.fr/wp-content/uploads/2019/06/laval04a.pdf) | 前者将可见速度估计扩到更细尺度以求亚格子应力。后者在二维中用 Gabor 波包演化亚滤波涡量并反馈。估计带外变量与演化带外变量都有先例。 |
| [Sabra 壳模型，2026，式 5–8](https://arxiv.org/html/2602.19875v1) | 将截止外的前两壳按学习漂移和随机项演化，并放回缺失三元组。壳模型局部连接，二维 Fourier 模态一般还接收远带贡献，一层无法闭合所有真实三元组。 |
| [Kostova 与 Guan，2026，§§2–4](https://arxiv.org/html/2610.12170v1) | 强迫二维 LES 已用集合 Kalman 反演，按 DNS 动能谱标定 16 个谱黏性参数。这里的区别在约束量、外层支撑和低成本计算，不能把谱校准本身当作首创。 |

因此应把可检验的贡献限定在**特定外层支撑、校准规则、边界投影及实测预算下的组合**。未找到完全相同的组合，不能据此断言首创。

## 3　两条可复核的限制

**耗散率。** 若额外项仅为外层 $-d_kW_k$ 且 $d_k\ge0$，其自身消耗的拟涡能和能量之比为
$$
\frac{\epsilon_Z}{\epsilon_E}=
\frac{\sum_Q d_k |W_k|^2}{\sum_Q d_k |W_k|^2/|k|^2}.
$$
分母非零时，这是 $|k|^2$ 的加权平均，完整外层限于 $[1024,2048]$，奇切向限于 $[1025,1985]$。先对两种速率分别作正权时间平均也成立。若 $d_k=a+b|k|^2$ 且 $a,b\ge0$，记 $M_j=\sum_Q|k|^{2j}|W_k|^2$，范围进一步收紧为 $[M_0/M_{-1},M_1/M_0]$。这些界不直接约束带间交换、含内层项的总通量或有符号回传。

**96² 回绕。** 在这种支撑上 $p+q=k+96m$ 的非零 $m_x$ 强制 $p_x=q_x=-k_x=\pm32$，另一轴同理。因此严格内带无回绕。仅保留外层切向奇数时，两奇相加为偶，也不可能回到保留的外层。完整外层则可从对边的两个速度分量沿切向做长度 96 的循环卷积，减去对边造成的应力。利用实场共轭只需两条独立边，每边两逆两正一维复变换。若修正应力本身，角点双重计入须加回一次。

按[本地应力符号](../../alternating/direct_color.py)，设 $A_p=ip_xW_p/|p|^2,\ B_p=ip_yW_p/|p|^2$。必须以**输出波数**计算 $k_xk_y(A*A-B*B)_k+(k_y^2-k_x^2)(A*B)_k$ 的污染。例如取 $W_{(-32,1)}=1$ 和共轭项。相同输入对绕到 $k=(32,2)$，贡献为 $-98112/1025^2$，直接用真频率的 Jacobian 会得到零。两轴都绕回时只有 $p=q=-k$，这一项对最终涡量符号恰为零。四张二维变换之外的边计算应单列，不能略去。

## 4　同方程的公开挑战者

沿用[已有公开对照核查](../../reserve/RIVALS.md)。以下工作仍不能给出同一单帧、同一 30 轨、99–499 档及相同三项预算的外部排名。

- **有预训练入口的强多帧对照。** [Sun 等 TSM-PDE，表 2](https://arxiv.org/pdf/2302.08105#page=7) 与[配置](https://github.com/Edward-Sun/TSM-PDE/blob/main/tsm/configs/tsm_kolmogorov_forcing.gin)确认同黏度、拖曳、强迫。64² 对 2048² DNS，涡量相关超过 0.8 的时长，LI 为 7.910，HiPPO 32 帧、4 步捆绑为 9.481。[作者脚本](https://github.com/Edward-Sun/TSM-PDE/blob/main/reproducing_scripts.md)和[权重目录](https://drive.google.com/drive/folders/19dVHw8G8-0RCK2Y7p-oGlG2lzfKJwQ8S)可查。未读取权重内容或执行推理。若从同一粗帧自推前缀，须计费、保留全部时长并注明适配。不能提供 31 帧真实未来。
- **同方程且隐状态可由单帧产生。** [Transported Memory Networks，§§4.1–4.5](https://arxiv.org/html/2502.18591v1) 从速度编码初始隐状态，在 64² 上与 2048² 参考比较 16 条轨道的相关时间及 $k^5E(k)$ 绝对误差。图 7 报告两维隐状态在该谱指标已接近原 LC。[PDE-Refiner，§4.3 表 1](https://papers.nips.cc/paper_files/paper/2023/file/d529b943af3dba734f8a7d49efcb6d09-Paper-Conference.pdf#page=9)也在同方程预测速度增量，主要指标为相关超过 0.8 的时长。未核实可直接加载的这两项 KF 权重。
- **接近的长时反例。** [Thermalizer，图 7、附录 A.1](https://arxiv.org/html/2503.18731v1) 报告 64² 涡量经十万步后的谱，但同处写出 $\nu=0.001$ 与 Re=10,000。[生成配置](https://github.com/Chris-Pedersen/thermalizer/blob/7357d40737e4ab17fe6807a2795662b3c88230b8/thermalizer/kolmogorov/data/data_config.yml)为 Re=5,000，[生成器](https://github.com/Chris-Pedersen/thermalizer/blob/7357d40737e4ab17fe6807a2795662b3c88230b8/thermalizer/kolmogorov/data/run_kolmogorov.py#L17)取其倒数，即 0.0002。[独立模拟函数](https://github.com/Chris-Pedersen/thermalizer/blob/7357d40737e4ab17fe6807a2795662b3c88230b8/thermalizer/kolmogorov/simulate.py#L56)才默认 0.001。这些信息不足以确认发表结果的实际黏度和可复用权重。
