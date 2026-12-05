"""Check every planned run without a GPU: runs benchmark_real_8b.py --dry-run for each distinct configuration,
which validates the proof files, the memory plan and the arguments. Output goes to <grid>/dry/.

Usage, from the project directory, with the hf environment:
    uv run --project code/envs/hf python code/experiments/poster/dryrun.py [NAME_PART ...]
With arguments, only runs whose name contains one of them are checked (for example 8b_b8_c8192).
"""
import json
import os
import subprocess
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                      # <project>/code/experiments/poster -> <project>
GRID = PROJECT / os.environ.get('QSPEC_GRID', 'results/poster_grid')   # run directories, job list, receipts
REL = GRID.relative_to(PROJECT)
jobs = json.loads((GRID / 'jobs.json').read_text())
seen = {}
for j in jobs['timing'] + jobs['profile']:
    a = j['args'][2:]                       # drop run_isolated_jit.py --
    if sys.argv[1:] and not any(x in j['name'] for x in sys.argv[1:]):
        continue
    sig = (j['model'], j['setting'], j['batch'], j['cap'], j['k'], j['profile'])
    if sig in seen:
        continue
    out = str(REL / 'dry' / j['name'])
    a = a[:a.index('--out')] + ['--out', out, '--dry-run']
    p = subprocess.run([sys.executable] + a, cwd=str(PROJECT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    last = (p.stdout.strip().splitlines() or [''])[-1] if p.returncode == 0 else (p.stderr.strip().splitlines() or ['?'])[-1]
    seen[sig] = (p.returncode, last[:300])
    print(j['name'], p.returncode, last[:300], flush=True)
bad = {k: v for k, v in seen.items() if v[0]}
print('checked', len(seen), 'failed', len(bad))
if not seen:
    sys.exit('no planned run matches ' + ' '.join(sys.argv[1:]))
sys.exit(1 if bad else 0)
