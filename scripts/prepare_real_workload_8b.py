"""CPU-only pinned 8B retokenization of the same AIME/MATH cohort."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload_8b import build


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=PROJECT/'results/P2/real_workload_8b/workload.json')
    p.add_argument('--samples-per-problem',type=int,default=2);a=p.parse_args()
    workload=build(PROJECT,samples_per_problem=a.samples_per_problem);a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists() and json.loads(a.out.read_text())!=workload:raise ValueError('Changed 8B workload; fresh output required')
    atomic_json(a.out,workload);print(json.dumps(dict(status='CPU_WORKLOAD_ONLY',fingerprint=workload['fingerprint'],
        model=workload['model'],eos_ids=workload['eos_ids'],**workload['retokenization'])))


if __name__=='__main__':main()
