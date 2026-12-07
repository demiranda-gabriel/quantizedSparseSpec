#!/bin/bash
# Start the two demo engines (one 40 GB A100 each) and wait until both are ready.
# Usage, from anywhere:  bash code/demo/start.sh [SESSION_DIR]      (default: results/demo/session)
#   default            run both engines here, in the background, on the GPUs DEMO_GPUS (default "0,1").
#                      Use this inside a GPU job or on a GPU machine. Logs: SESSION_DIR/<side>/worker.log
#   DEMO_HQ=hqb        submit them as two one-GPU HyperQueue jobs instead (the authors' cluster set-up).
# Loading takes two to five minutes. Stop the engines with /stop in the view, or: tui.py --stop
set -eu
FP=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd); cd "$FP"      # the project directory that contains code/
S=${1:-results/demo/session}; HQ=${DEMO_HQ:-}
rm -rf "$S"; mkdir -p "$S/requests" results/logs
export HF_HOME=${HF_HOME:-$FP/hf_cache} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
if [ -n "$HQ" ]; then
  for SIDE in base fast; do
    $HQ submit --name qspec:demo_$SIDE --cpus 3 --resource gpus/nvidia=1 --cwd "$FP" \
      --stdout "$FP/results/logs/demo_$SIDE.%{JOB_ID}.%{INSTANCE_ID}.out" --stderr "$FP/results/logs/demo_$SIDE.%{JOB_ID}.%{INSTANCE_ID}.err" \
      --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 --env OMP_NUM_THREADS=3 --env TOKENIZERS_PARALLELISM=false \
      --env CC=gcc-14 --env CXX=g++-14 --env CUDAHOSTCXX=g++-14 --env PATH="$FP/code/envs/sparsespec/.venv/bin:$PATH" \
      -- code/envs/hf/.venv/bin/python code/demo/launch.py --side $SIDE --session "$S" | tail -1
  done
else
  IFS=, read -r GPU_BASE GPU_FAST <<< "${DEMO_GPUS:-0,1}"
  [ -n "${GPU_FAST:-}" ] || { echo "DEMO_GPUS must name two GPUs, for example DEMO_GPUS=0,1"; exit 2; }
  export PATH=$FP/code/envs/sparsespec/.venv/bin:$PATH
  CUDA_VISIBLE_DEVICES=$GPU_BASE nohup code/envs/hf/.venv/bin/python code/demo/launch.py --side base --session "$S" > results/logs/demo_base.out 2>&1 &
  CUDA_VISIBLE_DEVICES=$GPU_FAST nohup code/envs/hf/.venv/bin/python code/demo/launch.py --side fast --session "$S" > results/logs/demo_fast.out 2>&1 &
  echo "started both engines in the background on GPUs $GPU_BASE and $GPU_FAST"
fi
echo "waiting for both engines ..."
state() { grep -o '"state": "[a-z ]*"' "$S/$1/status.json" 2>/dev/null | cut -d'"' -f4; }
N=0
until [ "$(state base)" = ready ] && [ "$(state fast)" = ready ]; do
  printf '\r  base: %-12s fast: %-12s' "$(state base || true)" "$(state fast || true)"; sleep 5; N=$((N+1))
  if [ -z "$HQ" ] && [ -z "$(jobs -r)" ]; then echo; echo "an engine exited; see results/logs/demo_*.out and $S/*/worker.log"; exit 1; fi
  if [ -z "$HQ" ] && [ $N -gt 240 ]; then echo; echo "not ready after 20 minutes; see $S/*/worker.log"; exit 1; fi
done
echo; echo "ready. Check both engines with:"
echo "  $FP/code/envs/hf/.venv/bin/python $FP/code/demo/tui.py --session $FP/$S --check"
echo "and open the demo with:"
echo "  $FP/code/envs/hf/.venv/bin/python $FP/code/demo/tui.py --session $FP/$S"
