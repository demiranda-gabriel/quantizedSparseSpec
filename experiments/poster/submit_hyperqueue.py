"""Submit grid jobs to a HyperQueue server (the authors' cluster setup): one A100 and 3 CPUs per job.

Usage, from the project directory:  python3 code/experiments/poster/submit_hyperqueue.py [timing|profile|all] [NAME ...]
Site-specific: `hqb` is the authors' HyperQueue client. Without HyperQueue, use run_all.sh on a GPU node.
Receipts (name -> job id) are appended to <grid>/receipts.json; names with a receipt are skipped unless named.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
FP = HERE.parents[2]
GRID = FP / os.environ.get('QSPEC_GRID', 'results/poster_grid')
jobs = json.loads((GRID / 'jobs.json').read_text())
which = sys.argv[1] if len(sys.argv) > 1 else 'all'
names = set(sys.argv[2:])
todo = (jobs['timing'] if which in ('timing', 'all') else []) + (jobs['profile'] if which in ('profile', 'all') else [])
rpath = GRID / 'receipts.json'
receipts = json.loads(rpath.read_text()) if rpath.exists() else {}
logs = FP / 'results/logs'
env = ['QSPEC_GRID=%s' % GRID.relative_to(FP), 'HF_HOME=%s/hf_cache' % FP, 'HF_HUB_OFFLINE=1', 'HF_DATASETS_OFFLINE=1', 'OMP_NUM_THREADS=3', 'TOKENIZERS_PARALLELISM=false',
       'CC=gcc-14', 'CXX=g++-14', 'CUDAHOSTCXX=g++-14', 'PATH=%s/code/envs/sparsespec/.venv/bin:%s' % (FP, os.environ['PATH'])]
for j in todo:
    n = j['name']
    if names and n not in names:
        continue
    if os.environ.get('GRID_ONLY') and not any(n.startswith(p) for p in os.environ['GRID_ONLY'].split(',')):
        continue
    if n in receipts and not names:
        continue
    cmd = ['hqb', 'submit', '--name', 'qspec:grid_' + n, '--cpus', '3', '--resource', 'gpus/nvidia=1', '--cwd', str(FP),
           '--stdout', '%s/grid_%s.%%{JOB_ID}.%%{INSTANCE_ID}.out' % (logs, n), '--stderr', '%s/grid_%s.%%{JOB_ID}.%%{INSTANCE_ID}.err' % (logs, n)]
    for e in env:
        cmd += ['--env', e]
    cmd += ['--', 'bash', str(HERE / 'run_job.sh'), n]
    msg = subprocess.check_output(cmd, universal_newlines=True, stderr=subprocess.STDOUT)
    receipts[n] = int(re.search(r'job ID: (\d+)', msg).group(1))
    rpath.write_text(json.dumps(receipts, indent=1) + '\n')
    print(n, receipts[n], flush=True)
