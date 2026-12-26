# KF256 预留轨道读取器

[切分登记](../SPLIT.md)固定 [Yi He 的 KF256 数据](https://doi.org/10.5281/zenodo.14801580)中 `v_vort_train/v_vort_270_299.npy` 的全部 30 条轨迹。本阶段只读取既有的 `kf-index.json`、`train.tail` 和登记文件。未下载、解压或查看真实的训练成员。真实 HTTP 响应、ZIP 本地头、数据描述符和 NPY 头仍待正式开封后核查。

[目录复核记录](metadata.json)来自 ZIP64 中央目录。登记文件的 SHA-256 必须为 `43bb1bb3656219beb67a5c70c28b408e83ceb5fc0281f9d9c04c4f7c4b9928cf`。使用保存的原始索引和末 128 KiB 目录片段，两者的长度及 SHA-256 也已固定。

|量|值|
|---|---:|
|完整 ZIP 字节数|35,077,184,112|
|选定记录首字节|19,352,875,946|
|下一条目首字节，排除|22,981,487,244|
|选定记录共计|3,628,611,298 字节|
|其中 DEFLATE 数据|3,628,611,189 字节|
|解压后 NPY|3,932,160,128 字节|
|目录 CRC32|`425038a7`|

相邻偏移差包含本地头及尾随数据描述符，合计 109 字节。具体分界在本地头读到后按字段计算。只取上述半开区间，均分为 72 个连续请求，每段 50,397,379 或 50,397,380 字节。HTTP 末字节为闭区间，最后一次以 22,981,487,243 结束。

## 可执行命令

如果从空目录开始，可先执行以下两条。`$work` 指向自选工作根目录。随本研究保留的 [Zenodo 元信息快照](kf-index.json) 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 归属 Yi He，记录原样保存，含会随时间变化的访问计数。末段片段从原站读取，后续校验它的长度和 SHA-256。

```sh
cp source/kf-index.json "$work/kf-index.json"
curl -fsSL --range 35077053040-35077184111 --max-filesize 131072 \
  'https://zenodo.org/api/records/14801580/files/v_vort_train.zip/content' -o "$work/train.tail"
```

在 `experiments/reserve` 运行。默认只核验目录，不创建缓存，不发网络请求。合成测试禁用网络。

```bash
export work=/tmp/gp-cfd.0hloznch
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$work/env/bin/python"
taskset -c 0 nice -n 15 "$py" -B -m source --work "$work"
taskset -c 0 nice -n 15 "$py" -B -m source.selftest
```

**完成登记并允许开封后**，设置 `ssd` 为高速盘已有临时目录。省略 `--spool` 时默认用 `$work`。下列第一条完成下载和完整预检，断点恢复可原样重跑。第二条可选，在本地重新读取全部压缩分段，离线核验。

```bash
taskset -c 0 nice -n 15 "$py" -B -m source --work "$work" --spool "$ssd" --fetch
taskset -c 0 nice -n 15 "$py" -B -m source --work "$work" --spool "$ssd" --verify
```

[下载器](cache.py)在 `$ssd/kf256-reserve-270-299/` 保存压缩分段、`manifest.json`、`events.jsonl` 和锁文件。正常持久负载为上表的 3,628,611,298 字节和少量元数据。修复单段时最多另需一个临时分段。全程不落盘解压后的 NPY。`--timeout` 默认 120 秒，`--attempts` 默认每段最多 8 次，顺序请求。遇到短读、断连、429 或临时服务器错误会重试。

必须收到 HTTPS 206、准确的 `Content-Range` 及归档总长度。校验可用的 `Content-Length`、无编码响应和实收字节数。拒绝整包 200 响应，不读取其正文。每段计算 SHA-256，落盘回读相等后原子换名并更新清单。续传先重算已有段的 SHA-256，仅补齐缺失、未完整记录或损坏的段。若补取的内容与已记下的 SHA-256 不同，则终止并记录。

Zenodo 公布的是完整 ZIP 的 MD5。这里不下载全包，无法核实该 MD5。分段 SHA-256 用于检测本地变动，首次下载时没有独立发布的分段哈希可供验证。整项校验依据登记时已固定的成员 CRC32 和长度，并另存整个压缩记录、完整解压 NPY、每条轨道及每个起点的 SHA-256。CRC32 不能提供密码学认证。

## 隔离预处理接口

[流式解析器](stream.py)先用至多 1 MiB 的解压块完成预检。核对本地头、精确压缩边界、数据描述符、解压长度和 CRC32，要求 128 字节 NPY 头、`(30,500,256,256)`、C 顺序和 `<f4`。整项成功才将清单标为 `verified`。第二遍从本地按原顺序迭代，逐条比对已封存的 SHA-256，交出最后一条前再次完成整项核查。接口不会隐式联网。

```python
from source import iter_trajectories, verified_info

seal = verified_info(work, spool=ssd)
initial_digests = seal["initial_sha256"]
internal_duplicates = seal["repeated_initial_pairs"]
for i, trajectory in iter_trajectories(work, spool=ssd):
    # i 为 0 至 29，文件中的编号为 270 + i
    # trajectory 是独立分配的 (500, 256, 256) C 连续 float32，含 t=0
    private_preprocess(i, trajectory)
    del trajectory
```

每条占 125 MiB。及时释放引用可避免多条同时驻留。起点摘要是 `trajectory[0]` 以小端 FP32 按 C 顺序排列的原始字节 SHA-256，不含文件头。内部重复对使用本地编号。与其他已用轨道的碰撞检查由持有既有摘要的隔离预处理器执行，所有重复项仍需保留并标识。预测进程只应取得登记允许的起点，未来参考摘要由隔离预处理器封存至预测结束。提前退出、校验失败及未完结的轨道会在事件日志留痕，硬中断后还可从部分清单恢复。

## 测试范围

[合成夹具](selftest.py)模拟大于 4 GiB 的绝对偏移、109 字节记录开销、普通与 ZIP64 两种宽度的有签名及无签名描述符、跨块轨道及高压缩比数据。[离线结果](synthetic.json)还覆盖断点续传、429 重试、单段修复、缓存清单损坏、错误范围响应、CRC32 不符、NPY 类型或形状错误及 Fortran 顺序。合成测试不验证 Zenodo 服务端或真实轨道内容。
