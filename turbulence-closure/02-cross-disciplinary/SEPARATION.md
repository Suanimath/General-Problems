# 理论对照 · 两个可见波为什么需要两条不同的记忆通道？

[第二轮首页](README.md) · [模型与统一余项界](MEMORY.md) · [与直接加密网格的比较](DYNAMICS.md)

**最重要的结果**　存在一个可显式写出的二维受迫流族，NGM4 与 NGM6 对某个低波数壳的长期平均能量都漏掉同一个正的四次项。保留两对高模的衰减反馈可把该误差由 $\Theta(\varepsilon^4)$ 降至 $O(\varepsilon^6)$。这里 $\varepsilon$ 是激励振幅，不是时间步长、滤波宽度或网格尺度。证明只用频率支撑、守恒和收敛展开。这个弱非线性例子并非充分发展的湍流，也没有与所有公开模型比较。

## 1　构造和记号

使用[记忆篇](MEMORY.md)的二维周期涡量方程和无混叠径向截断。取

$$
p=(2,1),\quad r=(1,-3),\quad
5=|p|^2,\quad 10=|r|^2,\quad
10\le K^2<13 .
$$

非零初值和外力只在 $\pm p,\pm r$。真解可以是全方程，也可以是至少含 $p+r,p-r$ 的对称圆盘细 Galerkin 参照。两者都在下述子格内封闭，

$$
\Lambda=\{mp+nr:m,n\in\mathbb Z\},\quad
|mp+nr|^2=5m^2-2mn+10n^2\ge4m^2+9n^2 .
$$

因此可见的非零子格点仅为这两对。两波非平行且长度不同，首轮真实相互作用产生

$$
k_+=p+r=(3,-2),\quad q_+=13,\qquad
k_-=p-r=(1,4),\quad q_-=17 .
$$

本篇 $q_\pm$ 特指两条通道，不是其他章节中对全部隐藏模取的极值。作用仅产生自身倍频的配对共线，系数为零。按 $m+n$ 的奇偶分组，两个低波都是奇类，每次卷积的奇偶性相加。因此对任意仅含这两个低波及共轭的 $w$，有 $PN(w)=0$。所有保留输出波矢相加规则的纯二次瞬时项也为零，包括带任意阶高斯梯度权重的 NGM。这个结论依赖无混叠。同一性质在已解析低模的高斯坐标变换下不变。

**保留两对隐藏模。** 对 $S=\{\pm k_+,\pm k_-\}$，(M1) 简化为

$$
\begin{aligned}
\dot w&=-\Gamma w+f+P L_w z,\\
\dot z_\pm&=-\gamma_{q_\pm}z_\pm+b_\pm(w),\\
b_+(w)&=\tfrac7{10}w_p w_r,\quad
b_-(w)=-\tfrac7{10}w_p\bar w_r .
\end{aligned} \tag{A1}
$$

这里 $z$ 是两对共轭模合成的场。$p\times r=-7$，$1/10-1/5=-1/10$，所以乘积系数如上。$P N(z)=0$，$S L_w z=0$，因为前者是偶类，后者是奇类。模型正好等于只在四对模上做 Galerkin。它需要两个额外复状态，即四个实自由度。对这个特殊族，[式 (M3)](MEMORY.md)中第三阶隐藏波不可能与奇类低模相加回到奇类低模。

## 2　周期响应给出的长期误差

设 $\nu>0,\ \alpha\ge0$，选择线性响应和相应的涡量外力

$$
a_p(t)=1,\qquad a_r(t)=e^{i\Omega t},\qquad
f(t)=\varepsilon(\partial_t+\Gamma)a(t).
$$

共轭隐含补齐。$\Omega=0$ 时为常值外力。比较 $\Omega$ 不同时保持**线性响应振幅相同**，外力的幅值会随频率变。每个工况内所有方法使用完全相同的外力。比较有界小解的一个整周期平均，稳态时取常数。取 $4M A_0|\varepsilon|<1$，$A_0=4$。从零开始的弱受迫解与该小响应的关系见第 6 节。

NGM4、NGM6 的小响应为 $\varepsilon a$，理由是第 1 节中的零配对。对精确流与 (A1)，由[式 (M5)](MEMORY.md)及奇偶性，

$$
P\omega=\varepsilon a+\varepsilon^3 w_3+O(\varepsilon^5),\qquad
w=\varepsilon a+\varepsilon^3 w_3+O(\varepsilon^5).
$$

隐藏二阶系数 $z_2$ 由 $b(a)$ 线性驱动，低模三阶系数由 $g_3=P L_a z_2$ 驱动。具体为

$$
(z_2)_+=\frac{(7/10)e^{i\Omega t}}{\gamma_{13}+i\Omega},\qquad
(z_2)_-=\frac{-(7/10)e^{-i\Omega t}}{\gamma_{17}-i\Omega},\qquad
(\partial_t+\Gamma)w_3=g_3. \tag{A2}
$$

### 2.1　用两个守恒量交叉核对反馈符号

记 $D=(-\Delta)^{-1}$。对任意实场 $x$ 都有 $\langle x,N(x)\rangle=\langle Dx,N(x)\rangle=0$。在 $a$ 处沿 $z_2$ 求导，得到

$$
\langle a,g_3\rangle=-\langle z_2,b(a)\rangle,\qquad
\langle Da,g_3\rangle=-\langle Dz_2,b(a)\rangle .
$$

定义 $X_p=2\Re(\bar a_p(g_3)_p)$，$X_r$ 同理。令 $C=2(7/10)^2=49/50$，$\tau_q(\Omega)=\gamma_q/(\gamma_q^2+\Omega^2)$。代入 (A2) 后，

$$
\begin{aligned}
X_p+X_r&=-C(\tau_{13}+\tau_{17}),\\
X_p/5+X_r/10&=-C(\tau_{13}/13+\tau_{17}/17).
\end{aligned}
$$

解得

$$
\boxed{X_p=C\left(\tfrac3{13}\tau_{13}+\tfrac7{17}\tau_{17}\right)>0,\qquad
X_r=-C(\tau_{13}+\tau_{17})-X_p<0.} \tag{A3}
$$

这是对低波 $p$ 的正反馈，同时两可见波合计仍向隐藏模输出能量和拟涡能。全域净耗散并不能推出每个壳都应当耗散。若一个方法在 $p$ 壳上禁止**全部非线性净输入**，它同样会漏掉这一效应。该陈述不等同于断言任意局部应力裁剪都满足这个假设。

### 2.2　可直接比较的主指标

令 $g_5>0$ 为给定滤波器在 $|k|^2=5$ 的响应。参考指标为该壳过滤动能的周期平均 $\bar y_5$。只有 $\pm p$ 在这一壳上有贡献。因 $a_p=1$，对三阶低模方程取周期平均可得 $2\Re\overline{(w_3)_p}=X_p/\gamma_5$，此处上横线表示时间平均。于是

$$
\bar y_5=\frac{g_5^2}{5}\left[\varepsilon^2+\varepsilon^4\frac{X_p(\Omega)}{\gamma_5}\right]
+O(\varepsilon^6). \tag{A4}
$$

| 预测方法 | $5$ 壳平均能量的绝对误差 | 使用的条件 |
|---|---|---|
| NGM4、NGM6、同截断纯 Galerkin | $\frac{g_5^2 X_p}{5\gamma_5}\varepsilon^4+O(\varepsilon^6)$ | 二次项无法在可见集合内闭合 |
| 静态消去 $z_q=b_q(w)/\gamma_q$ | $\frac{g_5^2[X_p(0)-X_p(\Omega)]}{5\gamma_5}\varepsilon^4+O(\varepsilon^6)$ | $\Omega\ne0$，零频时此首项消失 |
| 两条衰减通道 (A1) | $O(\varepsilon^6)$ | 保留真实的频率响应 |

任意固定正权的整条平均谱误差范数也分别是 $\Theta(\varepsilon^4)$ 和 $O(\varepsilon^6)$，因为一个壳已给出前者下界，而 (M5) 控制全部低模。若报告平方损失，分别变为 $\Theta(\varepsilon^8)$ 和 $O(\varepsilon^{12})$。不将幂次之差换算成一个未经测量的百分比。

### 2.3　不用渐近符号也能判断的充分条件

令 $S_0=A_0|\varepsilon|$，$\varrho=4MS_0<1$，$V=S_0\varrho^2$，$R=S_0\varrho^4/(1-\varrho)$。由级数估计，三阶项范数至多 $V$，两个系统的五阶及以上低模余项各至多 $R$。令

$$
B_{\rm tail}=\frac{g_5^2}{5}\big[2|\varepsilon|R+(V+R)^2\big],\qquad
B_{\rm sig}=\frac{g_5^2 X_p}{5\gamma_5}|\varepsilon|^4 .
$$

展开 $p$ 模绝对值平方即可知参考与 (A1) 各自相对 (A4) 显式两项的偏差至多 $B_{\rm tail}$。故当 $3B_{\rm tail}<B_{\rm sig}$ 时，(A1) 的误差至多 $2B_{\rm tail}$，未校正 NGM 的误差至少 $B_{\rm sig}-B_{\rm tail}$，前者严格更小。这个判据只用已知参数，非常保守。它给出的充分域非空，因为左边为六次阶而右边是正的四次项。

## 3　比单一记忆时间更强在哪里？

若仅用单个公共实系数 $\tau$ 预测 $g_3^{\rm common}=\tau P L_a b(a)$，则 (A3) 前的两个方程会把 $\tau_{13},\tau_{17}$ 一并换为 $\tau$。同时匹配两个方程要求

$$
2\tau=\tau_{13}+\tau_{17},\qquad
(1/13+1/17)\tau=\tau_{13}/13+\tau_{17}/17 .
$$

由于两个半径不同，除非 $\tau_{13}=\tau_{17}$，否则无解。$\nu>0$ 时两个实部在 $\Omega^2=\gamma_{13}\gamma_{17}$ 恰好相等。此处不能用这两个功率宣称双通道更好。其他频率上，单一系数仍可以调到只匹配某一个功率。这个反例只针对指定的公共系数形式，不涵盖所有动态 MZ 方法。

## 4　为什么两个频率能排除一类无记忆模型？

考虑同一组固定参数的低模方程

$$
\dot w=-\Gamma w+f+\mathcal C(w).
$$

假设 $\mathcal C$ 在原点三次连续可微，$\mathcal C(0)=D\mathcal C(0)=0$，与全部空间平移可交换，只看当前低模，不读外力设定、历史、时间、外部状态或工况标签。该类包含已匹配线性阻尼的许多光滑闭合。允许各向异性。论证不覆盖能取得不同外力频率后重新拟合的模型。

**证明。** 任意平移等变的多线性 Taylor 项，其输出波矢为输入波矢之和。可由对每一 Fourier 输入施加平移并比较字符直接看出。因此两个输入的二次项必为零。三次项在 $p$ 的输出只能是 $a_p|a_p|^2$ 和 $a_p|a_r|^2$ 的线性组合，因为 $p,r$ 线性无关。它在第 2 节两个协议下是同一个常数。平移等变性还使子格支撑保持不变，因为输入的所有平移对称性必须被输出继承。小周期解由衰减卷积的不动点得到，三阶余项为 $o(\varepsilon^3)$。于是其 $p$ 壳平均能量的四次项系数为与频率无关的同一实数。

取 $0\le|\Omega_1|<|\Omega_2|$。式 (A3) 中每一项都随 $|\Omega|$ 严格下降，故由三角不等式，

$$
\liminf_{\varepsilon\to0}
\frac{\max_{j=1,2}|\bar y_{5,\mathcal C}(\Omega_j)-\bar y_5(\Omega_j)|}{\varepsilon^4}
\ge\frac{g_5^2}{10\gamma_5}\big[X_p(\Omega_1)-X_p(\Omega_2)\big]>0 . \tag{A5}
$$

(A1) 在两个协议上的同一比值都趋于零。这个结论说明了具体缺失的信息。若直接给静态模型外力频率，它可把 (A2) 的传递函数硬编码进去。若给它时间导数、延迟坐标或递归状态，也已不在上述类中。此处的障碍不来自神经网络容量。

## 5　单步从零隐藏状态开始，与经典 t-model 比较

另取无外力问题，初值 $u$ 为 $u_p=u_r=1$ 和共轭，其他全为零。这里 $u$ 表示涡量初值。令 $b=S N(u)$，$a_1=-\Gamma u$。参考低模与两通道模型都满足

$$
w(t)=e^{-\Gamma t}u+\tfrac12 t^2 P L_u b+O(t^3).
$$

$\langle u,P L_u b\rangle=-\|b\|^2<0$，所以前述 NGM4、NGM6 的纯线性低模解有严格的 $\Theta(t^2)$ 状态误差。

为核对下一阶，写 $w^*=P\omega$，$v=Q\omega$。真实隐藏模展开为

$$
v=t b+\tfrac12t^2[Q L_u(a_1+b)-\Gamma b]+O(t^3).
$$

在这个子格中，奇类低模与奇类模耦合只输出偶类。故 $P L_u Q L_u b=0$，$S L_u b=0$，$P N(b)=0$。这样 (A1) 的低模方程沿真轨道与真实反馈相差 $O(t^3)$，积分后低模误差为 $O(t^4)$。这里用到局部光滑性和相同初始条件，参照为光滑解或固定细 Galerkin。

对照选经典零隐藏初值形式 $r_t(t,w)=t P L_w Q N(w)$，见 [Hald 与 Stinis](https://arxiv.org/abs/math/0610255)。沿真实低模代入，真实反馈减 $r_t$ 的二次系数是

$$
g_2=\tfrac12 P L_u[-Q L_u a_1-\Gamma b]
=\tfrac12P L_u\sum_{\sigma=\pm}(\gamma_5+\gamma_{10}-\gamma_{q_\sigma})\,b_\sigma .
$$

这里 $b_\sigma$ 含共轭。用能量内积复核可得

$$
\langle Du,g_2\rangle
=-\frac{49}{100}\left(\frac{\alpha+2\nu}{13}+\frac{\alpha-2\nu}{17}\right)
=-\frac{49}{100}\frac{30\alpha+8\nu}{221}\ne0 .
$$

所以真实低模减 t-model 低模为 $t^3g_2/3+O(t^4)$。两通道保留的不是单一的 $t$ 倍数。这里没有胜过所有高阶记忆展开的结论。若时间积分器本身仅有低阶局部精度，可能观测不到上述半离散阶数。

## 6　稳态分支和实际长期极限

对从零初值开始的同一强迫问题，线性响应的 $\mathcal X$ 范数至多为周期 $A_0$ 的两倍。若加强为 $8 M A_0|\varepsilon|<1$，可在共同小球内对两个解作差。初始差的半群项随时间衰减。卷积项在足够晚的时间区间受 $M$ 乘两解范数之和与差的尾部范数控制，乘子严格小于一。

具体地，记 $d_T=\sum_k\sup_{t\ge T}|\omega^{(1)}_k(t)-\omega^{(2)}_k(t)|$，$C=M(\|\omega^{(1)}\|_{\mathcal X}+\|\omega^{(2)}\|_{\mathcal X})<1$。从 $T$ 重新写变易公式，对 $t\ge T+s$ 有 $d_{T+s}\le(e^{-\gamma_1 s}+C)d_T$。取 $s$ 使括号小于一。模型 (A1) 同理。因此从零启动的长时均值也收敛到所比较的稳态或周期均值。NGM 的零初值响应在这个支撑上直接是受迫线性解。

## 7　结论边界

该族有意把首轮三元组放在截断外。直接把网格扩到两条隐藏波都可见的分辨率，也能取得相同的领先反馈阶。即使解析差距严格为正，也可能在实际黏度、噪声和有限精度下小到没有工程价值。没有用它替代预先约定的宽谱长期 LES 评测。
