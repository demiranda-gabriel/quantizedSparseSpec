"""P2.9 CPU-only committed-prompt/gold plan; does not execute inference."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import build_workload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=PROJECT/'results/A/pilot_vllm_bf16')
    p.add_argument('--samples-per-problem',type=int,default=2)
    p.add_argument('--out',type=Path,default=PROJECT/'results/P2/real_workload_1p7b/workload.json');a=p.parse_args()
    workload=build_workload(PROJECT,source=a.source,samples_per_problem=a.samples_per_problem)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists() and json.loads(a.out.read_text())!=workload:raise ValueError('Changed real workload; use a fresh output')
    atomic_json(a.out,workload)
    print(json.dumps(dict(status='CPU_WORKLOAD_ONLY',observations=len(workload['entries']),unique_problems=workload['unique_problems'],
        eos_ids=workload['eos_ids'],fingerprint=workload['fingerprint'],out=str(a.out))))


if __name__=='__main__':main()
