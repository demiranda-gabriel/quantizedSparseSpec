#!/bin/bash
# Submit a CPU-only helper to the private HQ lane. Usage: cpu.sh NAME CPUS CODE -- command...
NAME=$1; CPUS=$2; CODE=$3; shift 3; [ "$1" = "--" ] && shift
FP=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
hqb submit --name "tinyml:p7_cpu_$NAME" --cpus "$CPUS" --cwd "$FP/$CODE" \
  --stdout "$FP/results/logs/p7_cpu_$NAME.%{JOB_ID}.%{INSTANCE_ID}.out" --stderr "$FP/results/logs/p7_cpu_$NAME.%{JOB_ID}.%{INSTANCE_ID}.err" \
  --env HF_HOME=$FP/hf_cache --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false --env CUDA_VISIBLE_DEVICES= \
  --env PYTHONPATH=$FP/$CODE --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  -- "$@"
