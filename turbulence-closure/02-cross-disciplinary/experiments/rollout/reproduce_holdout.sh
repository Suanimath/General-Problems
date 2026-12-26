#!/usr/bin/env bash
# Usage: GPU_PYTHON=/path/to/python bash reproduce_holdout.sh /path/to/dns
# New executions use the verified GPU path for all frames. The historical
# mixed CPU/GPU archive is read only and is never overwritten.
set -euo pipefail
: "${1:?Pass the directory containing Case1-test.mat}"
DNS=$(realpath "$1")
[[ -f "$DNS/Case1-test.mat" ]] || { echo "Missing Case1-test.mat" >&2; exit 1; }
cd "$(dirname "$0")"
src="$PWD"
base="$PWD/tmp/.replay"
work="$base/rollout"
mkdir -p "$work/tmp/holdout" "$work/tmp/cuda_cache" "$base/gpu"
exec 9>"$base/.lock"
flock -n 9 || { echo "Another replay is running" >&2; exit 1; }
for file in HOLDOUT_PLAN.md solver.py ring.py native.py native_dns.c fastfft.py run.py budget_run.py \
            holdout.py gpu_holdout.py ../gpu/reproduce.py ../gpu/cuda_solver.py ../gpu/verify.py ../gpu/validation.json; do
  if [[ -e "$work/$file" ]]; then
    cmp "$file" "$work/$file" || { echo "Version change in $file. Preserve the previous replay separately." >&2; exit 1; }
  else
    cp "$file" "$work/$file"
  fi
done
cp test_holdout.py audit_holdout.py stress.py figures.py "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$work/tmp/mpl"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" CUDA_CACHE_PATH="$work/tmp/cuda_cache"
export TMPDIR="$work/tmp"
CPU0=${CPU0:-4}
GPU_PYTHON=${GPU_PYTHON:-python}
echo "Progress in $work/tmp/holdout/gpu.log"
taskset -c "$CPU0" "$GPU_PYTHON" -B -u - "$DNS" >>tmp/holdout/gpu.log 2>&1 <<'PYGPU'
from pathlib import Path
import sys
import torch
import gpu_holdout as g

path = Path(sys.argv[1])/"Case1-test.mat"
g.require(g.sha(path)==g.EXPECTED, "different dataset")
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
g.require(torch.cuda.is_available() and torch.cuda.device_count()==1,"one CUDA device required")
g.OUT.mkdir(exist_ok=True)
g.TMP.mkdir(parents=True,exist_ok=True)
version = g.setup()
with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
    for frame in (*g.FRAMES,*range(12)):
        g.require(version==g.setup(), "source or backend changed")
        print("GPU frame",frame,flush=True)
        g.experiment(path,frame,version)
PYGPU
taskset -c "$CPU0" python audit_holdout.py --verify-cache
taskset -c "$CPU0" python stress.py
taskset -c "$CPU0" python -m pytest -q -p no:cacheprovider test_holdout.py -k 'archive or derived_tables'
taskset -c "$CPU0" python figures.py
if [[ -f "$src/holdout/tables/frames.csv" ]]; then
  taskset -c "$CPU0" python - "$src" <<'PY'
import csv
import math
from pathlib import Path
import sys
from audit_holdout import METRICS

def read(folder):
    with (folder/"holdout/tables/frames.csv").open() as f:
        return {(r["frame"],r["regime"],r["method"]):r for r in csv.DictReader(f)}
left, right = read(Path(sys.argv[1])), read(Path.cwd())
assert left.keys() == right.keys()
for k, a in left.items():
    b = right[k]
    assert (a["status"],a["reference"]) == (b["status"],b["reference"]), k
    if a["ok"] == "1":
        for name in METRICS:
            assert math.isclose(float(a[name]), float(b[name]), abs_tol=2e-12, rel_tol=1e-8), (k,name)
print("All frame scores agree to numerical tolerance.")
PY
fi
echo "Replayed results in $work/holdout/tables"
