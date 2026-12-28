#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RMS_CORE=23 RMS_DUTY=.24 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=262144
for name in "$@"; do
    [[ "$name" == branch_* ]] || exit 3
    if [[ ! -f "models/$name.report.json" ]]; then
        ./run.sh cpu "${name}_official" verify.py "$name"
    fi
    ./run.sh cpu "${name}_audit_log" audit.py "$name"
    ./run.sh cpu "${name}_mount_log" mount.py "$name"
    ./run.sh cpu "${name}_beam_log" beam_audit.py "$name"
    ./run.sh cpu "${name}_dist_log" distortion.py "$name"
    ./run.sh cpu "${name}_csv_log" prescription_csv.py "$name"
    ./run.sh cpu "${name}_cone_log" branch_cone.py "$name"
    ./run.sh cpu "${name}_layout_log" layout.py "$name"
    sha256sum "models/$name.json" "models/$name.optiland.json" "models/$name.report.json" > "runs/$name.sha256"
done
