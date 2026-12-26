# 公开竞争者与可主张的范围

查至 2026-12-26。未查看新留出或预测。没有核实到同时使用 [Yi He 的归档](https://doi.org/10.5281/zenodo.14801580)、[预留 30 轨](SPLIT.md)、$64^2$ 两格高斯单帧、99 至 499 帧配对能谱误差、同三项成本及失败规则的外部成绩。下列工作限制了“全面领先”的说法，也提供了值得复验的强对照。

## KF256

**优先挑战者为 Google JAX-CFD 的学习插值 LI。** [Kochkov 等，PNAS，图 2、5](https://arxiv.org/pdf/2102.01010#page=5) 在 $64^2$ 交错速度网格上用学习插值保持高频能量。[原配置](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/jax_cfd/ml/physics_configs/kolmogorov_forcing.gin) 的 $\nu=10^{-3}$、速度强迫 $(\sin 4y,0)$、拖曳 $-0.1u$ 与本题相符。[推理入口](https://github.com/google/jax-cfd/blob/abc66018ad8181834e42f7ec49f5bd575b2fcef7/notebooks/ml_model_inference_demo.ipynb) 和 [LI 权重](https://storage.googleapis.com/gresearch/jax-cfd/public_models/LI_ckpt.pkl) 均公开。原论文对照 $2048^2$ DNS，考察 $k^5 E(k)$ 等，不能把 TPU 提速或图上谱差移用至本机。公平重评应从同一低通涡量构造交错速度，按真实时距输出，计入网络、投影、重采样。由高分辨率起点直接做面平均的原生入口另列，因其可携带带外信息。训练来源和数值精度也须披露。

**无学习补充为预期涡量法 AVM。** [Pietarila Graham 与 Ringler，式 26 和图 15](https://arxiv.org/pdf/1207.5852#page=24) 在另一强迫正压试验中用 $m=1$，扫描的最优预期时间为 $0.16$ 个时间步。可固定 $\theta=0.16\,\delta t$、$K=N/2$ 做移植检验。对可见带去高斯后的 $W$，令 $Bq=P[u(W)\cdot\nabla q]$，在 $-BW$ 上加
$$D=\theta K^{-2} B(-\Delta)BW.$$
两次使用同一速度。正交无混叠投影下 $B^*=-B$，故 $\langle W,D\rangle=-\theta K^{-2}\|\nabla BW\|^2$，且 $B(-\Delta)^{-1}W=0$ 使半离散能量不变。复用速度仍要多两逆一正变换。原文也指出耗散向低波数扩散，移植系数没有在 KF 上验证。

注意同名数据。[MENO](https://arxiv.org/html/2604.06881v1) 和 [MeLISA](https://arxiv.org/html/2605.05540v1) 的 KF256 数据说明分别是 $70\times180$、$70\times320$ 帧，不能把 PSDD 当作本项长期 $d_{\log E}$。

## Mosaic v0.4.0 前向 Kolmogorov

从[官方发布包](https://github.com/pasteurlabs/mosaic/releases/tag/v0.4.0) 单独取 `ns-grid/forward/kolmogorov/result.json`，通过 CRC32，解压后 SHA-256 为 `91701987ce0d8f3ad017d738a1d4013c4e924344ee2c6086220fbe4f528e5fd2`。用[原插值函数](https://github.com/pasteurlabs/mosaic/blob/v0.4.0/docs/scripts/scoreboard.py#L577-L630) 重算，与[发布页](https://docs.pasteurlabs.ai/projects/mosaic/latest/results/ns-2d-kolmogorov.html) 一致。表中成本单位为每模拟时间单位的毫秒。

| T4 求解器 | 10% 成本 | 插值分辨率 | 固定 64² 用时 | 64² 终点误差 |
| --- | ---: | --- | ---: | ---: |
| Exponax | 37.2631 | 64 至 128 | 29.5241 | 20.29% |
| jax-cfd | 41.8489 | 128 至 256 | 21.9652 | 47.97% |

官方八项中 Exponax 的 10% 成本最低。未查到同版同题有可重评结果更快的第三方。**固定 64² 时 jax-cfd 更快，两者均未达到 10%。** 本机必须另与[自研 ETD2](../mosaic/README.md) 同时比较。可加测 [Exponax 的 step_fourier](https://github.com/Ceyron/exponax/blob/v0.2.0/exponax/_base_stepper.py#L201-L239)，子步间留在谱域，只在观测点返回实空间，检验框架开销。该优化变体须单列并重计误差。上述范围限本题前向求解，不能推出跨硬件或完整 Mosaic 领先。
