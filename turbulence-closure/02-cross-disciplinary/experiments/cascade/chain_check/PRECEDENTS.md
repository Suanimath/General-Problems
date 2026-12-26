# 最接近的方程与文献先例

这里区分三件事。给定两条守恒律能固定一次分流的方向比例。要确定分流速率还需选输运方程。消去外带后返回怎样的通量，又取决于边界、线性损耗和时间近似。以下核对没有证明同一组合在文献中首次出现。

## 1. 邻接跳转的条件比例已有先例

取严格递减 \(b_j\) 并将一个源层的拟涡能向相邻低、高两层分配。若分配比例为 \(p_-,p_+\)，守恒给出
\[
 p_-+p_+=1,\quad b_{j-1}p_-+b_{j+1}p_+=b_j,\quad
 p_+=\frac{b_{j-1}-b_j}{b_{j-1}-b_{j+1}}.
\]
相应的能量向高频比例是 \(p_+ b_{j+1}/b_j\)。这是一种三层的 Fjørtoft 型限制，只固定分流方向，不能决定通量强度、相互作用频率或频谱斜率。[Fjørtoft 1953，Tellus](https://doi.org/10.1111/j.2153-3490.1953.tb01051.x)

若 \(k_j=\lambda^j,\ b_j\propto k_j^{-2}\)，则
\[
 p_+=\frac{\lambda^2}{1+\lambda^2},\qquad
 p_+ b_{j+1}/b_j=\frac{1}{1+\lambda^2}.
\]
这与 **Ditlevsen 2012** 式 (8)–(9) 中由中心壳向两邻壳的一次正向跳转完全相符。其能量式中的 \(\varepsilon=1+\lambda^{-2}\) 给向高频比例 \((\varepsilon-1)/\varepsilon\)，乘以 \(\lambda^2\) 即得拟涡能比例。该文还以周转时间控制随机事件，反向跳转使用相邻能量的几何均值。它没有把全部动态化成常系数线性方形层链。正式期刊版单署名，作者预印本的署名和式号不同。[Physics of Fluids 24, 105109](https://doi.org/10.1063/1.4761834)，[正式版第 5 页](https://www.gfy.ku.dk/~pditlev/papers/pof_2012.pdf#page=5)，[较早预印本](https://arxiv.org/abs/1201.0102)

本项目使用整数方层 \(j\)，令 \(u_j=M_j/j\)。每单位拟涡能的跳转速率为 \(2g_{j-1}/j,\ 2g_j/j\)，其比归一后正好等于上面的 \(p_-,p_+\)。**额外条件**是常 \(u\) 给零面通量，这相当于用与 \(j\) 成比例的权重做邻接详细平衡。结合内部双守恒后，才有 \(g_j(b_j-b_{j+1})=\kappa\) 只剩一个整体尺度。对 \(b_j=1/(cj^2)\) 取 \(\kappa=2D/c\) 正好恢复主式。有限边界仍需另外通量。

## 2. 连续输运项是 Lilly 二阶方程的冻结形式

令径向变量仍写 \(j\)，能量密度 \(E=M/(2cj^2)\)，故 \(u=2cjE\)。连续拟涡能通量为 \(F=-D j^3\partial_j u\)。由 \(H=F/(cj^2)-(2D/c)u\) 得
\[
 H=-\frac{2D}j\partial_j(j^3E),\qquad
 \partial_t E=\partial_j\!\left[\frac{2D}j\partial_j(j^3E)\right]-2(\alpha+\nu c j^2)E .
\]

[Lilly 1989](https://journals.ametsoc.org/view/journals/atsc/46/13/1520-0469_1989_046_2026_tdtgbe_2_0_co_2.xml) 研究两尺度供能的二维谱闭合。[L’vov 与 Nazarenko，式 (11)](https://arxiv.org/pdf/nlin/0605003#page=3) 明确列出其二阶形式。按本节记号，Lilly 输运通量为
\[
 H_{\rm L}=-b\sqrt{jE}\,\partial_j(j^3E)
          =-\frac{b\sqrt{j^3E}}j\,\partial_j(j^3E).
\]
只冻结 \(b\sqrt{j^3E}\) 为 \(2D\)，恰得项目里的连续输运项。更精确地，写 \(E=Aj^{-3}+\epsilon e\)，背景的 \(\partial_j(j^3E)\) 为零，一阶通量就是
\(-\epsilon b\sqrt A\,j^{-1}\partial_j(j^3 e)\)。取 \(2D=b\sqrt A\) 完全相同。这里仅对输运项线性化，耗散的归一、尺度 \(c\)、选择 \(D\) 的过程和边界条件要另行指定。该关系不代表周转率在真实惯性区与耗散区恒定，也未将 L’vov 与 Nazarenko 的四阶模型等同于本式。

离散电导也有直接的一维解释。若一个层距内不设分流，令 \(F\) 恒定，则
\[
 u(j)-u(j+1)=F\int_j^{j+1}\frac{dx}{D x^3}
 = F\frac{j^{-2}-(j+1)^{-2}}{2D}.
\]
所以主式电导精确等于该层距内的串联等效值。将 \(j(\alpha+\nu c j^2)u_j\) 集中到节点是离散化选择。此解释无需声称真实非局部三元作用只跨一个方层。

## 3. 扩散谱、闭合与降阶的边界

[Kraichnan 1974 的随机应变问题](https://www.ams.jhu.edu/~eyink/Turbulence/classics/Kraichnan74b.pdf) 和 [Aiyer 等的有限相关时间被动标量分析](https://arxiv.org/abs/1511.08206) 提供了随机拉伸、波数扩散与截止行为的物理背景。被动标量方程本身不能推出二维主动涡量同时满足的两个粗带通量。对本方程，更接近的代数先例是上面的 Lilly 通量。单壳物理预算也应与模型的代理层能量区分，参见[独立通量核查](../prior/SOURCES.md)。

三对角尾部的静态消元属于 Schur 补或端点导纳。用离散有限差分近似半无限区域的边界传递函数已有研究，例如 [Gaussian Spectral Rules for the Three-Point Second Differences，第一部分](https://doi.org/10.1137/S0036142997330792)。端口响应与正谱测度的关系也可参照 [Kwaśnicki 与 Mucha 关于扩展问题的工作](https://arxiv.org/abs/1707.02475)。本目录的[动态推导](MEMORY.md)直接对有限正定三对角矩阵作谱分解，无需套用这些论文中不同的网格、边界和收敛假设。

