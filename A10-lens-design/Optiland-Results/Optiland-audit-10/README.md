# Optiland 第一题和第二题

把 submit 里的两个镜头文件分别上传给对应题目。保留原有的第三题文件。所有结果均来自本机，未向网站提交。

| 题目 | 文件 | v2.1.0 原版 | 独立重追 | 公开榜首 |
| --- | --- | ---: | ---: | ---: |
| [多色 RMS](https://www.optiland.org/competitions/minimize-rms-spot-size) | rms.optiland.json | 4.2360110783446057e-05 | 4.2360110783872054e-05 | 0.0000455002 |
| [广角 MTF](https://www.optiland.org/competitions/wide-angle-lens-optimization) | wide_angle.optiland.json | 0.0029843630887122796 | 0.0029843630887606484 | 0.0038578180 |

榜单读取于 2026-12-28 01:08 UTC。两题得分都越低越好，网站数据只保留十位小数。第一题须结合显示精度判断，不能从相同显示值推出排名。第二题相对榜首显示分变化为 -22.6412%。

第一题的最小气隙接近零，只适用于名义几何光学计算。第二题使用有吸收的目录玻璃，按四个视场、三个波长，计入体吸收后最低瞳平均透过率约为 34.37%。另按无镀膜、非偏振逐界面相乘的近似计算，最低值约为 10.32%。这项估算不进入竞赛计分。


在本目录用 Python 3 依次运行以下命令，核对校验值、镜头、档案报告及约束。

    python3 verify.py --only rms
    python3 verify.py --only wide_angle

如需重新运行官方命令行，可给以上命令加上 --judge 和外部评测器目录路径。需要 [v2.1.0 固定环境](https://github.com/optiland/challenges-eval/tree/v2.1.0)。压缩包没有内置第三方引擎。
