# 可比性审查 · 2026-12-25

**2026-12-27 · 已暂停**　公开实现 LDG-EA 的同卡开发对照有正向结果。缺少同口径论文最优分及完整留出评测，保留复现差距，不宣称 SOTA。 见[GPU 研究快照](GPU-2026-12-26.md)。

**2026-12-26**　[外部来源核对](research/descriptor/reproduction.md)列明了正式论文、旧预印本及可执行公开版本的差异。本轮可复核的对手为 99.5 mm 双高斯公开 LDG-EA。403 是阈值下的设计份数，未找到可直接比较的官方最佳 F。

**2026-12-25 更新**　[公开双高斯基准审计](research/descriptor/STATUS.md) 发现论文焦距与实现不一致。原作者评分器已用于重新评价候选，完整搜索对照未完成。[2026-12-25 研究进度与结果](PROGRESS-2026-12-25.md)没有给出领域领先结论。

|来源|本轮确认或待核范围|
|---|---|
|[RESTORE](https://arxiv.org/abs/2509.23572) · [代码](https://github.com/ArjunTeh/automated_lens_design/tree/16c6dd6c0db7067120a92a368df47be5459c7331)|50 mm 起点和原目标可重跑。四焦距原始输入与统一预算仍不齐。|
|[Aperture-Aware](https://imaging.cs.cmu.edu/aperture_aware_lens_design/index_files/paper.pdf) · [高斯瞳积分](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v252/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Gaussian_Quadrature.html) · [厚度约束](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26101/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Thickness_Solves.html)|孔径边界、瞳积分和边厚求解均有先例。Q01 是对现有离散网格的等价实现。D01 联合消元是候选组合，未证明首创。|
|[ProtoLens](https://github.com/optiland/protolens/tree/a7a303804272d386d70a15f0f32aebf2dc8b6ae8) · [模型](https://huggingface.co/optiland/protolens/tree/0c46ad4f2ec66a04c68dac2394c63d6009da241d)|本轮取 1.2.0，MIT 代码，核对 8 文件固定哈希。CPU 快速模式实测另列，不继承旧版本计时。|
|[LensDesigner / LensArena](https://insait-institute.github.io/LensDesigner/) · [LensNet](https://lvsn.github.io/lensnet/)|项目页仍标注任务文件待发布。检索加精修与条件生成可参考，不能用成功子集 RMS 比单镜头。|
|[HyperLens](https://arxiv.org/abs/2612.13732) · [QGSO](https://github.com/LiGpy/QGSO)|像差引导多样性搜索和多物距联合成像分别需要独立任务。|
|[DeepLens](https://github.com/vccimaging/DeepLens) · [课程学习](https://www.nature.com/articles/s41467-024-50835-7) · [DiffOptics](https://github.com/vccimaging/DiffOptics) · [Optiland](https://github.com/optiland/optiland)|可作工程和交叉追迹参照，尚未做等价玻璃、光阑和波长映射。|

首轮为定向检索。未穷尽期刊、专利、博士论文与技术报告。旧文献数值见同目录 README。暂无跨这些任务的统一冠军证据。

### 圆瞳求积与 Cooke 412

[Forbes 的三乘三规则](https://www.montana.edu/jshaw/documents/13a%20Forbes%20-%20Gaussian%20quadrature%20pupil%20-%20JOSA%20A%201988.pdf) 是当前五阶代数精度的公开对照。C05、C06 给出 8 点构造和 7 点排除，C07 延伸到高阶。详见 [理论](research/cooke/THEORY.md)。[pyoptics 412](https://aeberspaecher.github.io/pyoptics/notebooks/412_global_optimization_saddle_points.html) 是固定处方的教学算例，和 [Delft 的极小值网络](https://opg.optica.org/ol/abstract.cfm?uri=ol-29-2-189)、[2021 年基于 OpticStudio 的进化搜索](https://arxiv.org/abs/2105.10541) 采用不同的系统和评分，不能合并排名。C08 用 [Optiland](https://github.com/optiland/optiland) 0.7.1 全部样例与额外四个样例进行外部积分复核。当前尚未确认文献中是否存在等价的非积式规则。
