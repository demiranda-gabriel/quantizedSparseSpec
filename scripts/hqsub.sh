#!/bin/bash
# Submit one tinyML GPU task to the hqb GPU lane (PROTOCOL.md): 1 A100, <= 3 CPUs, default priority.
# Site-specific: `hqb` is the authors' HyperQueue client. Elsewhere, run the final `uv run ...` line directly on a GPU node (see README).
# Usage: scripts/hqsub.sh <name> <env: hf|vllm|quant|sparsespec> <cpus> -- <python args...>
set -e
NAME=$1; ENV=$2; CPUS=$3; shift 3; [ "$1" = "--" ] && shift
FP=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)   # the project directory that contains code/
mkdir -p $FP/results/logs
hqb submit --name "tinyml:$NAME" --cpus "$CPUS" --resource gpus/nvidia=1 \
  --stdout "$FP/results/logs/$NAME.%{JOB_ID}.%{INSTANCE_ID}.out" --stderr "$FP/results/logs/$NAME.%{JOB_ID}.%{INSTANCE_ID}.err" \
  --cwd "$FP" --env HF_HOME=$FP/hf_cache --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
  --env OMP_NUM_THREADS=$CPUS --env TOKENIZERS_PARALLELISM=false --env CC=gcc-14 --env CXX=g++-14 --env CUDAHOSTCXX=g++-14 --env PATH=$FP/code/envs/sparsespec/.venv/bin:$PATH \
  -- uv run --project "$FP/code/envs/$ENV" python "$@"
