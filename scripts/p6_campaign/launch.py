"""Submit complete E1 cohorts under the project HyperQueue limit."""
import fcntl
import json
import re
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
P5 = PROJECT / 'results/P5_astra'
CODE = 'code_astra_closeout'
MATH = 'results/P2/real_workload_8b/workload.json'
MANIFEST = 'results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json'

def submit(group):
    path = ROOT / 'receipts.json'
    with (ROOT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = json.loads(path.read_text()) if path.exists() else {}
        pending = [(name, args) for name,args in group if name not in receipts]
        if not pending:
            return
        listing = json.loads(subprocess.check_output(['hqb','--output-mode','json','job','list'],cwd=PROJECT))
        active = {j['name']:j['id'] for j in listing if j['name'].startswith('tinyml:astra_')}
        if len(set(active)|{'tinyml:astra_p6_'+name for name,args in pending}) > 16:
            return
        for name,args in pending:
            jobname = 'astra_p6_'+name
            jobid = active.get('tinyml:'+jobname)
            if jobid is None:
                msg = subprocess.check_output(['code/scripts/hqsub.sh',jobname,'hf','3','--',*map(str,args)],cwd=PROJECT,universal_newlines=True)
                jobid = int(re.search(r'Job submitted successfully, job ID: (\d+)',msg)[1])
            receipts[name] = jobid
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(receipts,indent=2)+'\n')
            tmp.replace(path)
            print(name,jobid,flush=True)

def cohort(batch,cap,rep,ks,*,profile=False,workload=MATH,tag='math',code=CODE,manifest=MANIFEST):
    settings = [('base','bf16_full',4)] + [(a+str(k),arm,k) for k in ks for a,arm in [('full','w4_full'),('s20','w4_sparse')] if not profile or a=='full']
    jobs=[]
    for label,arm,k in settings:
        name=f'e1_{tag}_b{batch}_c{cap}_r{rep}_{label}'
        gate=(ROOT/'native_8b_k3' if k==3 else P5/('native_gate_8b' if k==4 else f'native_8b_k{k}'))/'capacity_kernel_gate/result.json'
        if not gate.is_file(): return []
        args=[f'{code}/scripts/run_isolated_jit.py','--',f'{code}/scripts/benchmark_real_8b.py','--model','Qwen/Qwen3-8B','--workload',workload,'--manifest',manifest,'--native-gate',gate,'--batches',batch,'--k',k,'--arms',arm,'--diagnostic-cap',cap,'--budget-ratio','.2','--mem-fraction','.85','--reserve-gib','5','--arm-seconds','2300','--max-seconds','2800','--stage-rows','--parallel-cdf','--fold-stall','--profile-components' if profile else '--timing-only','--out',ROOT/name]
        jobs.append((name,args))
    return jobs if rep==1 else jobs[::-1]

if __name__=='__main__':
    submit(cohort(16,2048,1,[4,6]))
    submit(cohort(16,2048,2,[4,6]))
    submit(cohort(32,1024,1,[4],profile=True,tag='profile'))
    submit([('native_8b_k3',[f'{CODE}/scripts/run_isolated_jit.py','--',f'{CODE}/scripts/benchmark_native_scaling.py','--model','Qwen/Qwen3-8B','--batches','4','--contexts','2048','--k','3','--unit','capacity_kernel_gate','--max-seconds','2700','--out',ROOT/'native_8b_k3'])])
