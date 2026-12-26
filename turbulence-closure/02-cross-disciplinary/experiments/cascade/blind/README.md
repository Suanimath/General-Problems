# KF256 后续 50 条的分阶段读取

只接受[登记](../HOLDOUT.md)中 [Yi He 的 KF256](https://doi.org/10.5281/zenodo.14801580) 成员 `v_vort_train/v_vort_300_349.npy`。沿用 [reserve 的原始索引、ZIP64 目录解析、分段缓存和流式校验](../../reserve/source/README.md)，固定旧源码及本次登记的 SHA-256。新旧缓存位于不同子目录，旧缓存无需存在。

[目录复核](metadata.json)给出半开区间 `[22981487244,29029165685)`。含本地头和描述符共 6,047,678,441 字节，按 120 个连续 Range 均分，每段 50,397,320 或 50,397,321 字节。中央目录给出解压长度 6,553,600,128 和 CRC32 `70db525e`。当前仅核对已授权目录及合成测试，真实 HTTP、局部头、描述符、NPY 布局和实际内容须待正式校验。没有校验整份 ZIP 的 MD5。

## 操作顺序

在 `experiments/cascade` 运行。默认只读 `$work/kf-index.json`、`$work/train.tail` 和本地登记、代码，不创建缓存。测试禁网，在本目录生成并删除合成夹具。

```bash
export work=/tmp/gp-cfd.0hloznch CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$work/env/bin/python"
taskset -c 0 nice -n 15 "$py" -B -m blind --work "$work"
taskset -c 0 nice -n 15 "$py" -B -m blind.selftest -v
```

后续由主流程按登记分阶段授权执行。`$spool` 是指定高速盘上的**父目录**，默认 `$work`。程序固定使用其下的 `kf256-cascade-300-349/`，拒绝重复嵌套、链接及冲突写入。预留至少 6.1 GB 空间。以下两条独立命令不得串成自动开封流程。

```bash
taskset -c 0 nice -n 15 "$py" -B -m blind --work "$work" --spool "$spool" \
  --fetch --rate-mib 8 --gap 1
```

`--fetch` 只顺序收取压缩字节。默认单请求，应用层按每次至多 1 MiB 读取限至 8 MiB/s，请求起始间隔至少 1 秒。校验 HTTP 206、Content-Range、长度与身份编码，记录分段 SHA-256 并回读。原样重跑只取缺失或损坏段，原有摘要必须吻合。首次下载完成时 CLI 为 `downloaded`，清单仍为 `partial`。已验证且重取后散列不变时保留原封存。此命令不解析成员、不解压。

```bash
taskset -c 0 nice -n 15 "$py" -B -m blind --work "$work" --spool "$spool" --verify
```

`--verify` 只走本地。先检查分段齐全，随后流式核验每段 SHA-256、实际 ZIP 头、DEFLATE 长度、描述符、CRC、NPY 布局、每轨及每个首帧的原始字节摘要。不生成轨道数组或解压文件。全部通过才写入 `verified` 状态。日志保留在 `events.jsonl`。摘要不能单独证明来源真实性，需结合登记目录和可信存储。

## Python 接口

从 `experiments` 导入 `from cascade.blind import verified_info, iter_trajectories`，从 `experiments/cascade` 则用 `from blind import ...`。两者均接受 `(work, spool=None)`，未核验会拒绝读取。`verified_info` 仅读已封存清单。`iter_trajectories` 重新流式校验，每次返回 `(i, x)`，`i` 为本地 0–49，原始编号 `300+i`，`x` 为独立的 C 顺序 `<f4`、形状 `(500,256,256)`。完整耗尽迭代器才能复核全成员。不要收集所有轨道或把该接口交给预测进程。

按登记，提取初值前须冻结正式方案。初值隔离程序负责跨组与组内的原始和可见初值查重，预测只接收封存的 64² 单帧，后续场仅用于评分。读取器只记录该成员内部的原始首帧重复对，不替代可见场或跨组查重。
