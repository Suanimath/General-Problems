# 从镜头文件到实验结果

这里区分三种操作。校验文件只用 Python 标准库。重新评测需要赛方固定版本。重做选材和优化另需 GPU 环境。所有产生同名结果的程序都建议在副本内运行。

## 校验提交文件

在完整研究包根目录检查清单，再进入本目录。SHA-256 用于核对传输和文件对应关系。

~~~bash
sha256sum --quiet -c SHA256SUMS
cd Optiland-Results
sha256sum -c Optiland-verified-04.zip.sha256
python3 Optiland-verified-04/verify.py
python3 test_verify.py -v
python3 research_check.py
~~~

如果只下载了提交包，直接在其解压根目录运行以下命令。

~~~bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
~~~

Python 3.10 及以上可以运行这些检查。verify.py 检查原生 JSON 与报告中的面形、材料、口径和光阑位置，核对验证光线、复算色质心分解与总分，核实密网格收敛及评测器环境。research_check.py 进一步按提交文件摘要核对原始候选、完整复评记录、榜单、畸变包围、复瞳损失分解、玻璃组合筛选计数和扰动试验。两者都读取已有报告。

## 重新运行比赛程序

使用 [challenges-eval v2.1.0](https://github.com/optiland/challenges-eval/tree/v2.1.0)，标签对应提交 7edc3fcfa29b8baab002d2a647a8ab275b66bb17。安装该版本 [锁定依赖](https://github.com/optiland/challenges-eval/blob/v2.1.0/requirements-lock.txt)，其中 Optiland 为 61f096bbf038b29a19681aabda5a061bf839b40c。参考 [主办方操作说明](https://github.com/optiland/challenges-eval/blob/v2.1.0/README.md) 检查源码与目录锁。原生处方用 Infinity 表示无限远和平面。请直接使用随附文件，避免通用 JSON 重写器改变数值。

在评分环境下执行以下命令。RELEASE 应指向含有 challenge_evaluator.py 的源目录。实测环境为 Python 3.12.3、NumPy 2.5.4、SciPy 1.18.1。关闭并行 BLAS 以限制本机 CPU 占用。

~~~bash
export RELEASE=/absolute/path/to/challenges-eval
export PYTHONPATH="$RELEASE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3 Optiland-verified-04/verify.py --judge "$RELEASE"
~~~

程序在独立临时目录中逐题从实际提交文件重新计算，核对正确性后输出 fresh judge score。加上 --only wide_angle 等参数即可只跑一题。每一题的完整输出都保存在 [本机复测日志](runs/rescore_04.log) 中。对外上传由用户自己完成。此脚本不登录网站、不提交处方。

## 附加物理检查

在完整研究包内的 Optiland-Results 目录中运行。区间程序需要 Linux、g++ 和支持 IEEE 754 的处理器。C++ 动态库仅在本地生成。复瞳自相关程序还需要与评分器一致的玻璃源文件。结果写入 runs 目录。

~~~bash
keys=(wide_angle/ring3 wide_angle/clear1 wide_angle/pol1 wide_angle/e1_0 wide_angle/dmatch rms/fixed20 rms/haf54 doublet/plane doublet/margin)
python3 chief.py "${keys[@]}"
python3 enclosure.py "${keys[@]}"
python3 enclosure.py wide_angle/ring3@19935 wide_angle/ring3@19936 \
  wide_angle/clear1@19925 wide_angle/clear1@19926 \
  wide_angle/pol1@20009 wide_angle/pol1@20010 \
  wide_angle/e1_0@19652 wide_angle/e1_0@19653 \
  wide_angle/dmatch@19935 wide_angle/dmatch@19936 \
  rms/fixed20@2938 rms/fixed20@2939 rms/haf54@2885 rms/haf54@2886 \
  doublet/plane@1243 doublet/plane@1244
(cd ../Optiland-WideAngle && python3 release.py)
python3 amplitude_bound.py 256 e1_0 ring3
python3 amplitude_bound.py 512 e1_0 ring3
python3 section.py Optiland-verified-04 > runs/section.json
~~~

区间脚本目前对每个提供的阈值输出覆盖结果或越界点。给 pol1 和各处方较紧的下端点使用小于真实峰值的阈值，是为了检验反例检测。解释见 [区间计算附录](INTERVALS.md)。section.py 按处方计算 d 线子午截面和七条光阑瞄准光线，包含三个主设计与 RMS 题的胶合备选。

## 重做搜索

- [六片 RMS](../Optiland-RMS/round3/REPRODUCE.md) 包括材质组合的筛选、四片局部模型、固定规格对照和 512 次误差抽样。
- [广角 MTF](../Optiland-WideAngle/REPRODUCE.md) 从公开示例开始，包含目录玻璃优化、离散复瞳和连续视场检查。
- [消色差双片](../Optiland-Doublet/REPRODUCE.md) 包括初值构造、玻璃对筛选、平面切阑对照和独立复评。

本机用独立的 CuPy 13.6、NumPy 2.1.3、CUDA 12 环境做高通量 FP64 搜索。先检查每个目录的 guard.py 及本机温度传感器、逻辑核、NVML 支持。日志记录的是整机测量值。CPU 精修与官方评分在另一套锁定环境中单线程运行。为了节约空间，未附编译产物、第三方环境、评测器源码或下载缓存。不同库的舍入和候选排序可能让搜索轨迹不同，最容易精确比较的是固定三份镜头文件的评分。

## 重新打包

snapshot.py 仅读取三张公开比赛页面的排行榜分数，按 UTC 分钟保存。已冻结的比较基准不会随新快照更改。以下命令使用新标签，避免覆盖随附提交包。

~~~bash
python3 assemble.py verified-91 fixed20 ring3 plane 20261227T1047Z
python3 Optiland-verified-91/verify.py
python3 archive.py Optiland-verified-04 local
sha256sum -c Optiland-research-local.zip.sha256
~~~

研究包与提交包各自有清单。研究打包器复查归档中三组原文件与报告是否逐字节相同，并验证每个条目的 SHA-256 和 ZIP 校验码。研究包保留早期 RMS 存档以追溯历史初值。中间日志里的本机用户目录和临时路径在打包时作了替换。当工作目录中已有新的快照或重跑的日志，研究包整体摘要会随之变化。

