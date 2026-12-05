"""Count correct answers per run from the grades stored with each answer. CPU only, reads files.

Every run directory holds records.jsonl with one graded answer per line. This script reads the run directories
listed in a results table and writes accuracy.json next to that table; poster/make_figures.py plots it in
panel 6 (pass it with --accuracy). The run directories are not in the repository, so this only works where
the grid was run. Rows of the table without records are counted and reported.

Usage, from the project directory:  python3 code/experiments/poster/accuracy.py results/poster_grid/grid.csv
"""
import csv
import glob
import json
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit(__doc__)
grid = Path(sys.argv[1])
out, missing = [], 0
for r in csv.DictReader(open(grid)):
    files = glob.glob(r['run_dir'] + '/*/records.jsonl')
    if len(files) != 1:
        missing += 1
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
target = grid.with_name('accuracy.json')
json.dump(out, open(str(target), 'w'), indent=0)
print('%d runs written to %s, %d rows of the table had no records' % (len(out), target, missing))
