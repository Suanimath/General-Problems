# 第三轮 Mosaic 的独立复算

按[登记](../REGISTER.md)锁定提交 `f8a9f2a8604dfcbe29b94cf519653607e4d36be1` 的 [39 个文件](pins.json)。主比较是 `octagon` 对 `fourier`，见报告 `main_results.fourier.registered`，分别列出首选方法通过前向检查及双方都通过时的判断。[合成核验](synthetic.json)覆盖 2,016 次调用、1,008 个不同输出位置、893 行主表和 11 种错误注入。它不包含真实预测成绩。

只读已计分的本地档案。`bridge.py` 校验前两轮独立核验代码的 SHA-256，只在单独命名空间里给旧函数绑定第三轮的清单、种子、网格和行数。重新使用[前一轮的封存、逐帧和配对核验](../../mosaic2/independent/README.md)及[首轮的官方评分和双精度路径](../../mosaic/independent/README.md)。正式复算不导入本轮主线计分器。合成测试使用主线作交叉验证。

- `metrics.json`、`audit.json` 和预测封条不齐全时不读取场。核验首轮起点索引、全部方法的计时表和运行环境。每次都对照输入、输出散列和相同结果标识，核对以 `202612263 + 1000 N + 10 r + s` 置种的块内顺序。只在八次输出位级一致时使用共同误差。独立报告按每个方法、网格和种子列起点、输出数组与文件的散列及重复次数。日志不能证明每次执行都按声明同步，核验也没有重新测量墙钟。
- 重放固定上游的速度重采样、FP32 误差、前向检查和 10% 插值。另以实值 Dirichlet 核及双精度独立重算，报告可能改变排序或达标的情况。官方每次成本剔除第一个种子并按物理时间归一，第一轮成本也会剔除种子 5 的首次构造。另列三个种子同步墙钟合计，含首次构造。七次预热重复按整轮配对抽样 20,000 次，不能解释为七套独立物理样本。
- 对每个同网格、同对手组合同时检查三起点均有限、终点误差中位数更低、三起点合计的预热墙钟中位数不增加和变换预算。记录逐轮达标数。10% 目标和 64² 固定网格目标分开。辅助组合满足条件不能取代登记的主对照。均无发散也不能推出长期稳定性优于对手。
- `fourier` 的准备后图每步 8 逆实加 2 正实。F 份输出另有 1 正实、F 逆实及 3+3F 个复数变换。每个复变换按两个实变换折算，F=4 得到 10S+35。严格口径给两个 Exponax 版本的预算均为下界 10S，另列 `fourier` 的含输入输出开销。原 Exponax 的实际步进图还有每步一次逆正往返。JAXPR 计数在编译优化之前，固定强迫准备单独处理。主机调度核验不执行设备代码，也不能验证最终 CUDA 内核的算术。

在 `octagon` 中，S 个规定步有 2S 个半步，开头四个半步各有四级，且每级两个相位。余下每半步一次，故共 2S+28 次平流。每次 2 逆加 2 正，另计初始速度两通道及四次输出的八通道。64² 下为 3,322 个实变换，含相同输入输出的 `oct_exact` 为 6,506 个。严格的八边形约束为 \(2\max(|i|,|j|)<\min(N,M)\) 和 \(3(|i|+|j|)<2M\)。任意三个保留模的带符号和的 1 范数严格小于 \(2M\)，非零整网格混叠只能沿一根轴平移一个周期。因此**同一状态**的两个互补采样原点平均会抵消该混叠。`support.py` 以独立 2N 网格直接平流核对所有 48 种形状与分辨率组合，也核对实际上传的投影、索引、时间系数和外力。该恒等式不保证两次不同状态的交替半步无混叠。

## 运行条件

从 `experiments/mosaic3` 运行。两个 JAX 版本分别在不同进程加载。合成测试单核运行，真实复算必须与主线生成起点、评分采用相同的 CPU 亲和性及线程设置。若 FP32 指纹有差异，会停止并明示，不能改用近似浮点比较代替散列。

首次生成来源记录时，给下方 `trace.py` 命令追加 `--freeze f8a9f2a`。程序逐个核对源文件与指定提交的内容，再写入 `pins.json` 和 `synthetic_budget.json`。复核已有记录时省略此参数。

```sh
export work=/tmp/gp-cfd.0hloznch
export mo="$work/mosaic" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' JAX_ENABLE_X64=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$PWD/independent"
export PYTHONPATH="$mo/vendor_tmp:$mo/gpu13:$mo/runtime13/py"
taskset -c 0 nice -n 15 "$work/env/bin/python" -SB independent/trace.py --work "$work"
export PYTHONPATH="$mo/host:$mo/vendor_tmp"
taskset -c 0 nice -n 15 "$work/env/bin/python" -B independent/selftest.py --work "$work"
# 仅在本轮结束、原始计分已保存并获准后使用
nice -n 15 "$work/env/bin/python" -B independent/verify.py --work "$work" --save
```
