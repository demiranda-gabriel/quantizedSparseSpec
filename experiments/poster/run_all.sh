#!/bin/bash
# Run jobs of the grid one after another on the current GPU. Finished jobs are skipped, so it can be restarted.
# Usage:  bash code/experiments/poster/run_all.sh [PREFIX ...]
#   no argument      every job (about 100 GPU-hours on one A100)
#   8b_b8_c8192      only jobs whose name starts with that prefix: the headline workload, 32 runs, about 10 GPU-hours
set -u
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); FP=$(cd "$HERE/../../.." && pwd)
G=${QSPEC_GRID:-results/poster_grid}
[ -f "$FP/$G/jobs.json" ] || python3 "$HERE/plan.py"
NAMES=$(python3 - "$FP/$G/jobs.json" "$@" <<'PY'
import json, sys
jobs = json.load(open(sys.argv[1])); prefixes = tuple(sys.argv[2:])
for j in jobs['timing'] + jobs['profile']:
    if not prefixes or j['name'].startswith(prefixes):
        print(j['name'])
PY
)
[ -n "$NAMES" ] || { echo "[grid] no planned run starts with: $*"; exit 2; }
FAILED=0; TOTAL=0
for NAME in $NAMES; do
  TOTAL=$((TOTAL+1))
  bash "$HERE/run_job.sh" "$NAME" || { echo "[grid] FAILED $NAME"; FAILED=$((FAILED+1)); }
done
echo "[grid] $TOTAL jobs, $FAILED failed"
[ "$FAILED" = 0 ]
