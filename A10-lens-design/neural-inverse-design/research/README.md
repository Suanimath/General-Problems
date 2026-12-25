# 本机复核

实验定义见 [PROTOCOL.md](PROTOCOL.md)，数据路径相对此目录。原始材料保留在 ../../L04/restore50。Python 3.12.3，Ubuntu 24.04，Intel Core Ultra 7 270K Plus，内存约 30 GiB。环境命令在仓库外建立虚拟环境运行。需 nvidia-smi 用于整机遥测，CPU 路线不依赖 CUDA 计算。

```bash
export P="$PWD" V="$(realpath ../../L04/restore50)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m pip install -r "$V/requirements.lock" psutil==7.2.2
(cd "$V/mac-partial" && sha256sum -c SHA256SUMS)
python "$V/test_verify.py"
python test_research.py
```

请在独立副本重跑，另选未用的结果目录或在新副本将 results 改名留存。pupil、paired、native、replicate 按已完成文件续跑。不同版本不得复用旧结果。配对实验每个文件含起点、请求轨迹、选中面表、计时和两档复核。0 为对照，1 为联合消元。原始分差方向为对照减联合。D01 的两位数字依次表示接触消元和焦距消元。

```bash
python pupil.py
python design.py
RUN=D02 python paired.py
RUN=D03 python paired.py
python native.py
python replicate.py
```

按 ../../L04/REPRODUCE.md 在仓库外准备固定上游，将环境变量 U 指向该检出目录，W 指向新的临时目录。以下重放不依赖 GPU。archive 的 steps=500 只配置评分器，不是完成的步数。

```bash
for run in D01 D02 D03 D04 D05; do
  (cd "$U" && python "$V/replay.py" "$P/results/$run/archive.json") || exit 1
done
for run in D02 D03 D05; do RUN=$run python analyze.py; done
python compare.py
python - "$V" "$W" <<'PY'
from pupil import states
import json,sys
json.dump(dict(history=states(),pool=[],steps=500),open(sys.argv[2]+'/mac.json','w'))
PY
(cd "$U" && python "$V/replay.py" "$W/mac.json")
python "$V/diagnose.py" "$W/mac.json"
```

## R02

只从可信的本地专用目录恢复，pickle 不得从第三方下载。脚本校验上游、镜头和后端。每个外步后原子替换 state.pkl，保存链状态（含 Adam）、候选池、随机键、计数器和轨迹。将 STOP 文件放入运行目录可在下一外步边界停止，移走后原命令恢复。检查点为本机临时文件。运行时长含实际启动及编译，不含中间等待、失败重试或全部最后一步归档开销。资源记录为边界抽样，不能据此给出连续峰值。先禁用持久编译缓存。

```bash
unset JAX_COMPILATION_CACHE_DIR
cd "$U"
PAUSE_AT=1 python "$P/restore.py" "$W/split" 3 cpu  # 预期退出
python "$P/restore.py" "$W/split" 3 cpu
python "$P/restore.py" "$W/continuous" 3 cpu
python "$P/audit_resume.py" "$W/continuous" "$W/split"
python "$V/verify.py" "$W/continuous"
```

CUDA 另装 jax[cuda12]==0.5.3。实测插件、PJRT 0.5.3，CUDA 12.8、cuDNN 9.19、驱动 580.178.04，RTX PRO 4500 Blackwell 32623 MiB。明确选择 GPU 0 运行 probe.py 和 gpu_forward.py。独占后再用 restore.py 新目录 3 cuda 测试。GPU 长跑前需加进程外监控、显存峰值与持续降频处理，验证 CPU 与 GPU 的状态恢复差异。

P01 用另一环境安装 protolens==1.2.0、optiland==0.7.1、torch==2.11.0、psutil。设置 NUMBA_NUM_THREADS、MKL_NUM_THREADS、OMP_NUM_THREADS、OPENBLAS_NUM_THREADS 为 1，使用官方权重包及 SHA256SUMS，设置 PROTOLENS_BUNDLE 后执行 python neural.py。只存模型返回的处方和指标，不附模型与外部数据。

D05 事后边界容差和区间检查用 python sensitivity.py，再按上面方法重放 results/D05/relaxed.json。
