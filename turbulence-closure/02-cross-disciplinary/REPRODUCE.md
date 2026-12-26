# 结果复核与暂停位置

2026-12-26 16:39:10 UTC 已暂停。以下命令供复核归档时使用。没有运行中的本项目仿真或排队计划。文中路径以 `turbulence-closure/02-cross-disciplinary` 为工作目录。`work` 指单独的本地数据与计算目录。

## 从已提交的结果重建

[交互页](evidence.html)下载后在浏览器打开即可。它展示早期长期实验、短窗与离线快照，[覆盖清单和构建方法](report/README.md)说明量化和配对口径。最新 499 档距结果见[单独的第三轮表格](experiments/transport/README.md)。

已完成的数值评分表可在不运行流体求解器、不下载原始 DNS 的情况下复核。程序在临时目录写表，不改动提交的归档。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B experiments/rebuild.py --available --strict
(cd experiments/reference50/rk/extra17 && sha256sum -c data/checksums.sha256)
```

- `--available` 跳过没有正式评分的组。`--strict` 要求文本逐字节相同。去掉 `--strict` 允许 CSV 末位数值偏差。暂停前使用严格模式复核了 182 件文件，全部逐字节一致。这个数目不包含后续新增的九条参考的独立文件清单。
- 主环境为 Linux x86-64、Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1、h5py 3.16.0、mpmath 1.4.1。另有 CPU 小型自测入口 `bash experiments/check.sh`，需要 pytest、C++17 编译器、双精度 FFTW3 头文件和库以及 SymPy。`SYMPY_PYTHON` 可指定装有 SymPy 的另一个解释器。自测中需要三份完整旧参考的项目可能因本地档案不全而跳过。
- `experiments/transport/results/{extended,whole}` 的 `decision.csv` 给出配对裁决，`cost.csv` 给出所有批位计时，`tracks.csv` 保存各条首个失败位置。独立程序另存了 [extended](experiments/transport/independent/reports/extended-audit.json) 和 [whole](experiments/transport/independent/reports/whole-audit.json) 的报告。用已提交摘要重算无法重新测量过去的设备耗时。

## 原始输入与求解程序

| 来源 | 已存档入口 |
|---|---|
| [四工况 2D 湍流公开数据](https://doi.org/10.5281/zenodo.17173020) | [文件、滤波与离线比较](experiments/public_dns/README.md) · [短窗归档](experiments/rollout/ARCHIVE.md) · [PyTorch FP64 GPU 与 CPU 验证](experiments/gpu/README.md) |
| [KF256](https://doi.org/10.5281/zenodo.14801580) | [输入、版本与时间步](experiments/kf256/README.md) · [长期协议](experiments/climate/PLAN.md) · [第三轮设置](experiments/transport/FIXED.md) · [独立复核](experiments/transport/independent/README.md) |
| [Mosaic v0.4.0](https://github.com/pasteurlabs/mosaic/releases/tag/v0.4.0) | [短时前向任务与实现](experiments/mosaic3/README.md) · [原始求解器对照](experiments/mosaic/README.md) |
| [公开 JAX-CFD 模型](https://github.com/google/jax-cfd) | [输入转换和版本边界](experiments/learned/README.md) · [额外对手核查](experiments/challengers/README.md) |

本机长期谱积分采用 RTX PRO 4500、CuPy 14.3.0、CUDA runtime 12.9.79、cuFFT 11.4.1.4、NVRTC 12.9.86。原型的 JAX 推理使用隔离的 CUDA 13 环境。执行记录以各组 `run.json`、`validation` 和锁文件为准。机器有并行负载，墙钟和 CUDA 事件均为当次观测。原始 DNS、下载分片、外部网络权重、运行环境和完整临时求解缓存没有纳入 Git。数据来源与授权以各归档为准。

## 停止位置

- **Case 1 高雷诺数。** [31 个配置共 620 条预测](experiments/transport/results/viscous/complete.json)已封存，[部署计时](experiments/transport/results/viscous/times.csv)与[实际失败](experiments/transport/results/viscous/tracks.csv)均保留。独立 1024² RK4 参考由[原三条](experiments/reference50/rk/README.md)及[新完成的九条](experiments/reference50/rk/extra17/README.md)组成。第 15 帧停于第 39,500 步、物理时间 19.75，[断点文件校验值](experiments/reference50/rk/extra17/paused-15.sha256)对应本机缓存。另七条未启动。未对追加 17 条或全 20 条作最终精度裁决。
- **留出对照。** [30 条预留](experiments/reserve/REGISTER.md)与[50 条新成员](experiments/cascade/REGISTER.md)未执行正式长期预报。与 [LI](experiments/li50/REGISTER.md)、[LC、EPD](experiments/companions/REGISTER.md) 及[反馈模型](experiments/feedback/REGISTER.md)的这些配对均无结果。`companions` 已完成[设备单步比对](experiments/companions/validation/oracle-device.json)，[批量预检](experiments/companions/validation/paused.log)被人为中断，未取得正式放行。
- **数值校验。** [交替求积](experiments/alternating/CHECKS.md)经修正事件预期后 [196 项通过](experiments/alternating/validation/validation.csv)，包含 53 个按设计核对的失败事件，最大短时轨迹相对差为 8.46×10⁻¹⁴。[粗场双通量](experiments/cascade/validation/verified.json)完成 348 项设备检查。带外记忆的[首次失败](experiments/halo/validation/initial.log)及[检查器修正](experiments/halo/CHECKS.md)已保存，尚未重新执行完整 GPU 检查。上述设备校验均不等于实际长期精度或稳定性结果。
