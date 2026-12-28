# Optiland 三题手动提交记录

[三个原生 JSON 的压缩包](Optiland-submit-08.zip) · [提交前的榜单](snapshots/20261227T1201Z.json) · [逐题提交后的榜单](snapshots/20261227T1216Z.json) · [后续双片研究](../Optiland-Doublet/R3.md)

2026 年 12 月 27 日 12:17 UTC 核对了各题公开页面。RinChern（@suani）当时在三题均列第一。下表网页分数来自页面数据，保留十位小数。名次随新提交变化，最终结果由主办方确定。

| 题目与榜单 | 对应文件 | 本地 v2.1.0 | 网页第一 | 网页第二 |
| --- | --- | ---: | ---: | ---: |
| [RMS](https://www.optiland.org/competitions/minimize-rms-spot-size) | [rms.optiland.json](Optiland-submit-08/rms.optiland.json) | 0.000045501026551408936 | 0.0000455010 | 0.0000490689 |
| [广角](https://www.optiland.org/competitions/wide-angle-lens-optimization) | [wide_angle.optiland.json](Optiland-submit-08/wide_angle.optiland.json) | 0.003919361165019478 | 0.0039193612 | 0.0056071664 |
| [消色差双片](https://www.optiland.org/competitions/minimize-chromatic-aberration) | [doublet.optiland.json](Optiland-submit-08/doublet.optiland.json) | 0.004300572894198921 | 0.0043005729 | 0.0043006487 |

三题损失均为越低越好。双片与第二名的差距最小，约为 0.00176%。广角存在蓝光吸收和亚微米气隙问题，RMS 设计对装调误差敏感，双片焦距接近上限。这里归档的是比赛名义处方。

### 提交入口

登录后每题选择一个对应 JSON 文件，分别提交。[第 1 题 RMS](https://www.optiland.org/competitions/minimize-rms-spot-size/submit) · [第 2 题广角](https://www.optiland.org/competitions/wide-angle-lens-optimization/submit) · [第 3 题消色差双片](https://www.optiland.org/competitions/minimize-chromatic-aberration/submit)。压缩包仅用于下载和保存。

### 已提供给用户的文件校验值

以下 SHA-256 对应本地交付的字节。公开榜单不提供上传文件的散列，网页核对只涉及账号、名次和分数。

```text
186ca9df782a817652f2b0fa9bf31cd3508dfe44c004702553b14f24d14f6474  rms.optiland.json
1449362b4ad731bba31e7b2184db6cffbd115279468b28eccc05125711a5ed2f  wide_angle.optiland.json
fe12906d555e57cc4b0bec307d37beaf3479ef07264a7e68261a716262923c1b  doublet.optiland.json
1fb5cdb7f920aa8c61d3d9ac45e09a6b069482063b32be89841bb286d686a350  Optiland-submit-08.zip
```
