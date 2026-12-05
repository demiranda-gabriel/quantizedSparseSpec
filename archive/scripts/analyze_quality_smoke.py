"""Analyze full-generation quality smoke; no model/GPU imports."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import atomic_json
from qspec_archive.quality_smoke import PROJECT,analyze,markdown,read_runs

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',nargs='+',default=[str(PROJECT/'results/B'/('quality_smoke_'+arm)) for arm in
        ['target','sparse','quant_gptq-w4g128','combined_gptq-w4g128','quant_gptq-w3g128','combined_gptq-w3g128']])
    ap.add_argument('--out',type=Path,default=PROJECT/'results/B/quality_smoke_summary')
    ap.add_argument('--allow-missing',action='store_true')
    ap.add_argument('--bootstrap',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=20261122)
    a=ap.parse_args();rows,coverage=read_runs(a.runs,a.allow_missing)
    result=analyze(rows,n_bootstrap=a.bootstrap,seed=a.seed);result['coverage']=coverage
    a.out.mkdir(parents=True,exist_ok=True);atomic_json(a.out/'summary.json',result)
    tmp=a.out/'summary.md.tmp';tmp.write_text(markdown(result));tmp.replace(a.out/'summary.md')
    print(json.dumps(dict(status=result['status'],observations=len(rows),groups=len(result['groups']),out=str(a.out))))
if __name__=='__main__':main()
