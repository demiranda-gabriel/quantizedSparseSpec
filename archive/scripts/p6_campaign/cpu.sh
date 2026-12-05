#!/bin/bash
# Submit a CPU-only helper to the private HQ lane. Usage: cpu.sh NAME CPUS -- python-args...
NAME=$1; CPUS=$2; shift 2; [ "$1" = "--" ] && shift
FP=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
hqb submit --name "tinyml:astra_p6_cpu_$NAME" --cpus "$CPUS" --cwd "$FP" \
  --stdout "$FP/results/logs/astra_p6_cpu_$NAME.%{JOB_ID}.%{INSTANCE_ID}.out" --stderr "$FP/results/logs/astra_p6_cpu_$NAME.%{JOB_ID}.%{INSTANCE_ID}.err" \
  --env HF_HOME=$FP/hf_cache --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false --env CUDA_VISIBLE_DEVICES= \
  --env PYTHONPATH=$FP/${P6_CODE:-code_astra_p6} --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  -- "$FP/code/envs/hf/.venv/bin/python" "$@"
