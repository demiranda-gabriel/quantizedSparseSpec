"""Count correct answers per run from the grades stored with each answer. CPU only, reads files.

Every run directory holds records.jsonl with one graded answer per line. This script reads the run directories
listed in the results table and writes experiments/poster/data/accuracy.json, which poster/make_figures.py
plots in panel 6. The run directories are not in the repository, so this only works where the grid was run.

Usage, from the project directory:  python3 code/experiments/poster/accuracy.py [GRID.csv]
"""
import csv
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
grid = sys.argv[1] if len(sys.argv) > 1 else HERE / 'data' / 'grid.csv'
out = []
for r in csv.DictReader(open(grid)):
    files = glob.glob(r['run_dir'] + '/*/records.jsonl')
    if len(files) != 1:
        continue
    n = correct = truncated = 0
    for line in open(files[0]):
        x = json.loads(line)
        if x['entry'].get('scored') and x.get('grade'):
            n += 1
            correct += bool(x['grade']['correct'])
            truncated += bool(x['grade']['truncated'])
    out.append(dict(model=r['model'].split('/')[-1], batch=int(r['batch']), cap=int(r['cap']), setting=r['setting'],
                    k=r['k'], repeat=r['repeat'], n=n, correct=correct, truncated=truncated))
json.dump(out, open(HERE / 'data' / 'accuracy.json', 'w'), indent=0)
print(len(out), 'runs')
