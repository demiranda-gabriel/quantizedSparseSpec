"""Task 2: what remains between the measured round and the forwards-only bound (timing-mode rounds + profile forwards + warp microbenchmark). CPU only."""
import json
from pathlib import Path
import phases
ROOT = Path(__file__).resolve().parent
bench = {t['rows']: t for t in json.loads((ROOT / 'bench_warp/bench_warp.json').read_text())['timing']}
budget = json.loads((ROOT / 'prof_budget.json').read_text())
out = {}
for batch in (8, 16):
    cell = budget['b%d_c4096' % batch]
    for label in ('full6', 's206'):
        k = 6
        fwd = cell[label]['forwards_gpu_ms']
        row = dict(forwards_gpu_ms=fwd)
        for side in ('pre', 'post'):
            rounds = []
            for rep in (1, 2):
                run = ROOT / ('t2_b%d_c4096_r%d_%s_%s' % (batch, rep, side, label))
                if (run / 'DONE').exists():
                    res, ph = phases.phases(run)
                    rounds.append(k * ph['draft']['ms'] + ph['verify']['ms'] + ph['stall']['ms'])
            if not rounds:
                continue
            key = 'original_ms' if side == 'pre' else 'narrow16_ms'
            warp = k * bench[batch][key] + bench[batch * (k + 1)][key]
            r = sum(rounds) / len(rounds)
            row[side] = dict(round_ms=r, non_forward_ms=r - fwd, warp_ms=warp, rest_ms=r - fwd - warp, forwards_only_bound=r / fwd)
        out['b%d_c4096_%s' % (batch, label)] = row
    for side in ('pre', 'post'):
        steps = []
        for rep in (1, 2):
            run = ROOT / ('t2_b%d_c4096_r%d_%s_base' % (batch, rep, side))
            if (run / 'DONE').exists():
                steps.append(phases.phases(run)[1]['normal']['ms'])
        if steps:
            out.setdefault('b%d_c4096_base' % batch, dict(forward_gpu_ms=cell['base']['forward_gpu_ms']))[side] = dict(
                step_ms=sum(steps) / len(steps), warp_ms=bench[batch]['original_ms' if side == 'pre' else 'narrow16_ms'])
(ROOT / 't2_gap.json').write_text(json.dumps(out, indent=1) + '\n')
for name, row in out.items():
    print(name, json.dumps({k: ({a: round(b, 2) for a, b in v.items()} if isinstance(v, dict) else round(v, 2)) for k, v in row.items()}))
