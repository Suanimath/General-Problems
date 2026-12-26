#!/usr/bin/env bash
# Run in this directory, passing only the directory containing Case1-train.mat.
set -euo pipefail
cd "$(dirname "$0")"
: "${1:?Pass the directory containing Case1-train.mat}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider test_solver.py
python run.py --dns-dir "$1" --method bare visible ngm4 ngm6 ring0 ring1 band
python run.py --dns-dir "$1" --method bare visible ngm4 ngm6 ring0 ring1 band --tag half --dt .00025 --end 1
python run.py --dns-dir "$1" --method visible ngm4 ngm6 ring0 ring1 band --tag ab2 --scheme AB2 --end 1
python budget_run.py --dns-dir "$1"
python run.py --dns-dir "$1" --method ab001 ab010 ab011 ab100 ab101 ab110 cap --tag diagnostic --end .5
python run.py --dns-dir "$1" --method dns --n 512 --dt .00025 --end .5 --tag ref512
python run.py --dns-dir "$1" --method dns --n 1024 --dt .000125 --end .05 --stride .01 --tag ref1024
python run.py --dns-dir "$1" --method dns --n 1024 --dt .0000625 --end .05 --stride .01 --tag ref1024half --backend native
python run.py --dns-dir "$1" --method dns --n 1024 --dt .000125 --end .25 --tag ref1024long --backend native
python compare.py
python shift.py
python -m pytest -q -p no:cacheprovider
