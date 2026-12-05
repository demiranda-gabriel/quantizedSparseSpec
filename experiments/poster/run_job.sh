#!/bin/bash
# Run ONE job of the grid on the current GPU, then (for sparse drafts) its validation in the same allocation.
# Usage, from anywhere:  bash code/experiments/poster/run_job.sh NAME        (NAME as listed in <grid>/jobs.json)
# Safe to re-run: a finished run (DONE file) and a finished validation (TRACE_COMPLETE) are skipped.
# Needs one NVIDIA A100 and the environments of docs/setup.md. To run every job in order, see run_all.sh.
set -u
NAME=$1
FP=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd); cd "$FP"      # the project directory that contains code/
G=${QSPEC_GRID:-results/poster_grid}
export HF_HOME=${HF_HOME:-$FP/hf_cache} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} PATH=$FP/code/envs/sparsespec/.venv/bin:$PATH

# The engine must use the FlashInfer build from third_party/ (docs/setup.md); a stock build gives wrong timings.
flashinfer_version() { code/envs/sparsespec/.venv/bin/python -c "import importlib.metadata as m; print(m.version('flashinfer-python'))" 2>&1; }
FI=$(flashinfer_version)
echo "[grid] $(date -u +%FT%TZ) $NAME host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} flashinfer=$FI"
if [ "$FI" != "0.2.14.post1" ]; then echo "[grid] wrong FlashInfer build: $FI"; exit 3; fi

mapfile -t ARGS < <(python3 -c "
import json,sys;j=json.load(open('$G/jobs.json'));d={x['name']:x for x in j['timing']+j['profile']}[sys.argv[1]]
print('\n'.join(d['args']));print('VALIDATE=%d'%d['validate'])" "$NAME")
VALIDATE=${ARGS[-1]#VALIDATE=}; unset 'ARGS[-1]'

if [ ! -f "$G/$NAME/DONE" ]; then
  uv run --project "$FP/code/envs/hf" python "${ARGS[@]}"; rc=$?
  echo "[grid] $(date -u +%FT%TZ) run exit $rc"
  [ -f "$G/$NAME/DONE" ] || { echo "[grid] no DONE"; exit 4; }
fi
if [ "$VALIDATE" = 1 ] && [ ! -f "$G/validation/$NAME/TRACE_COMPLETE" ]; then
  uv run --project "$FP/code/envs/hf" python code/scripts/run_isolated_jit.py -- code/scripts/trace_sparse_replay.py \
    --source "$G/$NAME" --out "$G/validation/$NAME" --rounds 16 --start-round 32 --held-state; rc=$?
  echo "[grid] $(date -u +%FT%TZ) validation exit $rc"
  [ -f "$G/validation/$NAME/TRACE_COMPLETE" ] || exit 5
fi
echo "[grid] $(date -u +%FT%TZ) flashinfer_after=$(flashinfer_version)"
