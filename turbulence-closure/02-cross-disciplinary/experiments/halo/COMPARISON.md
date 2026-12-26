# 同参数长期神经闭合的可复现性补充

2026-12-26 核对 [van Gastelen、Edeling 与 Sanderse，Computers & Fluids 311, 107028](https://doi.org/10.1016/j.compfluid.2026.107028)。这项工作与 [KF256](../kf256/README.md) 的物理参数很接近。其[正式版第 12–13 页的式 (38) 和图 11–12](https://ir.cwi.nl/pub/36288/36288.pdf#page=12)使用 $\nu=0.001$、$\sin(4y)$、线性拖曳 0.1、$64^2$ 网格、2048² DNS 预热到 25 后推进 500 个时间单位，比较动能时间历程、分布和能谱。模型从衰减湍流训练迁移过去。这里的轨道、分辨率投影、离散方法、指标和实际积分时段并不完全相同，不能从论文曲线读出本实验的误差，不能把失败率或训练费当成零。

[正式版第 15 页数据可得性](https://ir.cwi.nl/pub/36288/36288.pdf#page=15)说明生成训练数据的代码与神经网络实现可向作者申请。访问的正式 PDF 的 SHA-256 为 `9864c4ec69aad3c29463cf86287847157f4d4b7f66fcd16521c8c6d8216f9b2a`。核对了作者公开的 [Energy_conserving_closure](https://github.com/tobyvg/Energy_conserving_closure/tree/dd084d08cef80e6c61b55f94c4143bc367cc2e0c) 与 [local_POD_overlap.jl](https://github.com/tobyvg/local_POD_overlap.jl/tree/fc43e90656b8afcbfc9d70ecd9c8e364c7354441) 对应树，没找到可以确证对应本文二维 SKEW 实验的已训练权重文件和版本化推理协议。[ECNCM_1D](https://github.com/tobyvg/ECNCM_1D) 是另一系统。

因此这篇研究列为可比物理问题、缺少本次可核验成绩的外部强对照。没有联系作者。本研究登记的学习模型使用 [Google JAX-CFD LI 的公开权重](../match/REGISTER.md)，两项方法要分开评价。另见 [其他公开候选和任务差异](../reserve/RIVALS.md)。
