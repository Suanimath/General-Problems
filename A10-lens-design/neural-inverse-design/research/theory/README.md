# T01–T08 复现

先读 [理论工作稿](THEORY.md)、[分阶段协议](PROTOCOL.md) 与[结果摘要](summary.txt)。沿用上级 README.md 的 Python 3.12 CPU 环境和固定上游版本。不要在存档上原地重跑。将完整仓库复制到独立新目录，保留 research/results/D05。将此目录的 T02 到 T07 文件夹移至其它位置留存。将 U 设为上游检出路径。以下命令从 theory 目录执行。

```bash
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="$PWD"
V="$(realpath ../../../L04/restore50)"
python test_optical.py
python test_reduction.py
python trial.py
python rays.py
python release.py
python balanced.py
python adaptive.py
python control.py
for id in T02 T03 T04 T05 T06 T07; do
  (cd "$U" && python "$V/replay.py" "$P/$id/archive.json") || exit 1
done
python report.py
python certificate.py
```

T01 由 test_optical.py 实现。T02 与 T03 的单个文件含所有方法的轨迹。T04 保留越界和边界记录，T05–T07 只研究相同的 27 个内部点。T06 记录完整梯度坐标，T07 记录不同积分的各场结果，T08.json 为逐点下界。archive 的 steps=500 只供同一评分器读取。T07 只增加固定八维的重放，另外两组原始分已在 T06 复核。T08 为代数检验。相对旧解的统计与九维直接对八维不可混用。所有结果均为开发诊断。
