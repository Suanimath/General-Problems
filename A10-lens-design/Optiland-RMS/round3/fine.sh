set -e
id="$1";shift
if (( $# ));then "$PYTHON" guard.py "ref$id" fine.py "$1" "models/$id"; fi
"$PYTHON" guard.py "judge$id" submit_local.py "models/$id"
"$PYTHON" guard.py "audit$id" audit.py "models/$id" >"runs/audit$id.log"
cat "runs/audit$id.log"
