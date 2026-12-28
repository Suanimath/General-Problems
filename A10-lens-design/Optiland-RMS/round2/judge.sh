set -e
id="$1"
shift
"$PYTHON" guard.py "ref$id" refit.py "models/$id" "$@"
"$PYTHON" guard.py "judge$id" submit_local.py "models/$id"
"$PYTHON" guard.py "audit$id" audit.py "models/$id" >"runs/audit$id.log"
cat "runs/audit$id.log"
