set -eu
for slot in "$@"; do
  id=co$slot
  SLOT=$slot "${PYTHON:-python}" guard.py "$id" conditional.py "$id" 384 st"$slot" >runs/"$id".log 2>&1 || { tail -10 runs/"$id".log;exit 1; }
  tail -4 runs/"$id".log|head -1
done
