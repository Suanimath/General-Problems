# 从原任务封存包重建判据

[程序指纹](pins.json)覆盖首轮上游适配器、固定协议与评测代码。这里独立复算输入、先后顺序、成本插值与判定，并有两项不读取本批真实轨道的测试。目录下 `trace.py` 用求解器环境 JAX 0.10.0（仅 CPU）展开标准调用树，模拟本地 CUDA 调度，核查阶段和变换数。`selftest.py` 用评分环境 JAX 0.12.1 写入并评估人工解析场，再注入六种错误，要求核验器全部拒绝。**同一进程只用一种 JAX 版本。**

从上级 `mosaic2` 运行。`work`、求解环境和评分环境见[复现说明](../../../REPRODUCE.md)。

```sh
# 求解器环境，强制只用 CPU
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu python -B independent/trace.py --work "$work"
# 评分环境，合成反例
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu taskset -c 6 python -B independent/selftest.py --work "$work"
# 评分环境，在同样的 CPU 亲和性、模型清单与真实原始数据就绪后
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu python -B independent/verify.py --work "$work" --save
```

`trace.py` 和 `selftest.py` 在上列设置下分别复现 [synthetic_budget.json](synthetic_budget.json) 和 [synthetic.json](synthetic.json)。若合成测试也使用全核，可复现[另一次诊断](synthetic_all.json)。两份合成结果只有独立双精度与 FP32 最大差异的四个数值不同，最大相对差距均小于 $2.3\times10^{-7}$，离散判断一致。原因见[首轮](../../mosaic/README.md)有关 CPU 亲和性的讨论。真实核验使用与生成初值、原任务评分相同的全核设置。合成试验不能代替归档实测。
