# Case 1 双精度 GPU 复现

在 `experiments/` 下用可访问 CUDA 的 Python 运行。依赖 PyTorch、NumPy、SciPy 和 h5py。输入为原始 `Case1-test.mat` 所在目录，启动时验证 SHA-256。每次传入全新的输出目录，保留原 CPU 存档和进行中的作业。示例中的 `DNS`、`OUT` 分别指数据目录和输出父目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u gpu/reproduce.py \
  --dns-dir "$DNS" --out "$OUT/check-00" --frames 0 --check-cpu

CUDA_VISIBLE_DEVICES=0 python -B -u gpu/reproduce.py \
  --dns-dir "$DNS" --out "$OUT/short-12" --mode short --frames 12

CUDA_VISIBLE_DEVICES=0 python -B -u gpu/reproduce.py \
  --dns-dir "$DNS" --out "$OUT/long-19" --mode long --frames 19
```

- 短窗按[冻结方案](../rollout/HOLDOUT_PLAN.md)从单帧分别启动 1024² DNS 和 128² LES。每帧有 1 条 DNS、4 条固定步长 LES、3 条额外的等名义变换量 LES。NGM6 两组共享同一条 500 步轨道。计时比较需另做同设备、同负载的配对测量。
- `--check-cpu` 只供短窗核验。需要已完成的 CPU 帧存档、`rollout/tmp/holdout/` 中对应的 DNS 投影缓存和本机 FFTW。此项会重算 CPU LES，正常 GPU 复现应省略。每个检查点比较谱系数对应的相对涡量场误差、分壳谱、标量评分和预算残差，另查 band 触发与封顶计数。
- 长窗按[长期方案](../long_run/PLAN.md)支持 0、9、19 号起点，默认每法 100000 步，步长 0.0005。可用 `--methods ngm6 band` 选尚未开始的轨道，用 `--long-steps 1000` 做短程核验。迁移从完整起点开始，不加载 CPU 运行中间态。
- FFT、非线性项、闭合、时间推进和逐步峰值检查使用 GPU 双精度。CPU 负责输入、常数构造、采样诊断和存档。默认启用 CUDA Graph，`--eager` 可关闭图捕获。记录首次越界的步号 `attempted`，在采样时同步设备并停止，`executed` 包含同步前已提交的步数。
- 每帧输出在 `frame_XX/` 下，只保存诊断、谱和摘要。核对每条轨道的 `status` 与完成清单中的文件哈希。GPU 事件时间 `gpu_s` 和主机同步耗时 `wall_s` 均按推进区间累计，准备及采样开销另计入 `total_wall_s`。与原 CPU 计时报表分开处理。

## 已验证的范围

[校验记录](validation.json)使用第 0 帧和 NVIDIA RTX PRO 4500。短窗 8 条轨道均完成，6 个采样时点的 DNS 投影场最大相对差为 5.92×10⁻¹⁴ 以下，7 条 LES 的最大相对差为 2.80×10⁻¹⁵ 以下。长期入口四法对照 `long_run/data/00-*` 的 0、500、1000 步，诊断量最大绝对差为 7.47×10⁻¹⁴ 以下。长时混沌轨道应另行比较统计量和失败率。此校验只能说明上述时间窗内的数值一致性。
