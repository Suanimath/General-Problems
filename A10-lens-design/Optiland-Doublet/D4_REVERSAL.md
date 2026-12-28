# 内部光阑共轭的符号定理

**结论**　在下面给出的范围内，即便不预设 F、C 两色在前后片内的动量同号，合法内部光阑也不能产生相当于物方前移的**正近轴主光线位移**。这是针对光阑共轭的排除结论。它没有排除球面光阑引起的有限孔径像差补偿，也没有证明 RMS 全局最优。

## 假设与记号

以 mm 计，首面顶点为原点，曲率 $c_1,\ldots,c_4$ 按光线顺序编号。两片厚度为 $t,d$，气隙为 $g$。采用 [上一节](D4_PUPIL.md) 的记号。三线折射率分别是 $n_\lambda,m_\lambda$，满足 $n_F>n_d>n_C>1$ 和相应的 $m$ 不等式。目录取本地冻结的 1,501 个不同三线光谱。设

$$
\kappa_i=1-1/n_i,\quad
\alpha_i=\frac{n_F-n_C}{n_i-1},\quad
\beta_i=\frac{m_F-m_C}{m_i-1}.
$$

在 $(y,n\theta)$ 坐标下，从 $(1,0)$ 入射。第 2、3、4 面的高度记为 $h_i,b_i,A_i$，间隙内与后片内的有符号动量记为 $u_i,w_i$。出射动量为 $-p_i$，近轴后焦 $D_i=A_i/p_i$。假定

1. $t,d>0$，$g\ge0$，且 $(\alpha_d-\beta_d)u_d>0$。最后一项来自比赛对阿贝数与前片孤立光焦度符号的要求。
2. $A_d>0$，$p_Fp_C>0$，$D_F,D_C\ge11$，$|D_F-D_C|\le\epsilon=0.100000001$。该上界略宽于 0.10，推导也适用于严格的 0.10。

3. $X=t|c_2|\le250$，$Y=tg c_2^2\le3800$，$d\le20000$。

第 2、3 项含有额外的数学适用条件。实际像面间距至少 60 mm 不自动推出两色近轴后焦满足这些条件。这里也没有给比赛增加总长限制。

## 第一步，消去后片动量符号

对 $(k,j)=(F,C),(C,F)$，令 $U=t c_1^2\kappa_F\kappa_C$、$q_k=\beta_k/\alpha_k$。由[第二轮的两色行列式恒等式](SECOND.md)和[展开式](D4_PUPIL.md)，得到

$$
\begin{aligned}
L_k&=U+(q_k-1)u_kh_j+q_k g u_Fu_C\\
&=\frac{p_Fp_C}{\alpha_k}\left[
 D_C-D_F-\beta_k\left(D_j+
 \frac{d\,w_Fw_C}{m_Fm_Cp_Fp_C}\right)\right].
\end{aligned}
$$

令 $K_i=(m_i-1)D_i>0$。末面折射给出 $w_i=-p_i(1+c_4K_i)$。对任意末面曲率，配方即得

$$
\frac{w_Fw_C}{p_Fp_C}
\ge-\frac{(K_F-K_C)^2}{4K_FK_C}.
$$

取 $D_*=11$、$R=(1+\beta_C)(1+\epsilon/D_*)$，则 $K_F/K_C$ 及其倒数均不超过 $R$。令 $\gamma=(R-1)^2/(4Rm_Fm_C)$。由于 $r+1/r$ 在 $r\ge1$ 上单调，且 $\beta_F<\beta_C$，目录上逐个后片精确核验

$$
\max_m\left(\frac{\epsilon}{\beta_F}+20000\gamma\right)
<10.756359 < 11 .
$$

因此 $L_F,L_C$ 均严格小于零。该结论包含 $w_F w_C<0$ 的情况。


## 第二步，排除间隙动量跨零

前片满足 $h_i=1-tc_1\kappa_i$、$u_i=(n_i-1)(c_2h_i-c_1)$。若 $u_Fu_C\le0$，则 $c_1c_2\ne0$，否则与 $u_d\ne0$ 矛盾。此时 $h_*=c_1/c_2$ 介于 $h_F,h_C$ 之间。记 $\Delta n=n_F-n_C$，$\Delta\kappa=\Delta n/(n_Fn_C)$。于是

$$
|h_k-h_*|\le t|c_1|\Delta\kappa,\qquad
|h_F-h_*||h_C-h_*|\le(t|c_1|\Delta\kappa)^2/4 .
$$

用 $|h_j|\le |c_1/c_2|+t|c_1|\Delta\kappa$ 及 $U>0$，有

$$
\frac{|u_k h_j|}{U}\le\alpha_j(1+X\Delta\kappa),\qquad
\frac{g|u_Fu_C|}{U}\le Y\frac{(\Delta n)^2}{4n_Fn_C}.
$$

右侧代入 $L_k$ 后，可能的负项相对于 $U$ 至多为

$$
|1-q_k|\alpha_j(1+250\Delta\kappa)
+q_k\,3800\,\frac{(\Delta n)^2}{4n_Fn_C} < 0.962525 .
$$

固定前片时，左侧关于 $\beta_k$ 为凸函数，只需按两端极值核验。故 $L_k>0$，产生矛盾。于是 $u_Fu_C>0$，且 $u_i/(n_i-1)$ 对 $\kappa_i$ 呈仿射关系，三色 $u_i$ 同号。


## 第三步，处理色散排序例外并确定高度

由于 $U\ge0$ 和 $g u_Fu_C\ge0$，由 $L_k<0$ 推出 $(\alpha_k-\beta_k)u_kh_j>0$。而 $\alpha_C=\alpha_F/(1-\alpha_F)$，$\beta$ 同理，故两个端点的排序相同。如果端点排序与 d 线一致，则 $h_F,h_C>0$。若相反，则 $h_F,h_C<0$，此时 $c_1>0$，$|h_i|<t c_1\kappa_i$，有

$$
\frac{|u_kh_j|}{U}\le n_k+X(n_k-1).
$$

目录内 2,251,500 个阿贝数不同的有序对中，端点无相等，90 对发生反序。对这些对逐项核验

$$
|1-q_k|[n_k+250(n_k-1)]<0.040403 .
$$

又得到 $L_k>0$ 的矛盾。因此 $h_F,h_C$ 均正，单调性给出 $h_d>0$。

将 $L_k$ 改写为 $U+u_k(q_k b_j-h_j)$。若 $u_k>0$，由 $b_j=h_j+g u_j$ 直接得 $b_j>0$。若 $u_k<0$，则 $L_k<0$ 要求 $q_k b_j>h_j>0$。当 $u_d<0$ 时，

$$
\frac{b(n)}{h(n)}=1+g(n-1)\left(c_2-\frac{c_1}{h(n)}\right)
$$

在 $[n_d,n_F]$ 上不增，因为括号从负值开始，导数为 $-tc_1^2/(n^2h(n)^2)$。所以 $b_d/h_d\ge b_F/h_F>0$。当 $u_d>0$ 时 $b_d>0$ 直接成立。


最终 $1,h_d,b_d,A_d$ 全正。若系统到光阑的矩阵第一行为 $(a,b)$，则近轴等效前移为 $-b/a$。在任一均匀介质内，从一个截面传播到下个截面时，$b/a$ 的增加量为 $\ell/(n a_{\rm in}a_{\rm out})$，由行列式为 1 直接得到。所有正厚度段增加量均为正，各折射面处该比值连续。初值为零，故首面及所有合法内部位置的等效前移均不为正。证毕。

## 数据核验与局限

[程序](d4_reversal.py)按冻结目录的 binary64 数值转精确有理数，输出[目录界、极值材料、90 个反序对和目录摘要](runs/d4PupilFull_constants.json)。这些常数以存储的折射率为准。不同版本或材料数据需重新核验。

[独立矩阵回放](runs/d4PupilFull_verification.json)核查了 14 份单独处方和 19,683 条存档记录，存档有重复，也含不合格候选。新条件覆盖其中 16,529 条，比先前检验多 769 条。保留原来的三色焦度和材料符号限制时，新增覆盖 636 条。新条件下共有 639 条后片动量反号，正前移为 0 条。其余范围确有正前移的样本。首片跨零与后片反号两条界分别用 1,501 个人造代数样本检验取等情形。它们不作为镜头方案。

r3limit 的 $X=6.4010$，$Y=0.2960$，后片厚 41.381 mm，三处后续折射面的等效前移分别为 −112.302、−114.081、−161.586 mm。这个结论同样适用于满足假设的扩束分支。仅改变光阑位置无法实现所需的近轴主光线位移。不同光学结构可能通过其他像差变化降分，定理并未给出普适的评分下界。

在本目录按 D4.md 的 CPU 环境核验，不需要 GPU 或新一轮设计搜索。

~~~bash
python d4_reversal.py constants d4PupilFull 250 3800 11 20000 .100000001
python d4_reversal.py replay d4PupilFull
~~~

