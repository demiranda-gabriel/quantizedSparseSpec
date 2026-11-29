"""Task 2 step 1: per-round time budget from component profiles (diagnostic runs; not throughput claims). CPU only.

Usage: budget.py PREFIX   (reads PREFIX_b{8,16}_c4096_{base,full6,s206}, writes PREFIX_budget.json)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def load(run):
    it = next((ROOT / run).glob('b*_*/iterations.jsonl'))
    res = json.loads((it.parent / 'result.json').read_text())
    phases = defaultdict(lambda: dict(n=0, wall=0., comp=defaultdict(lambda: [0., 0.])))
    for line in it.open():
        row = json.loads(line)
        p = phases[row['phase']]
        p['n'] += 1
        p['wall'] += row['wall_seconds']
        for name, m in row.get('components', {}).items():
            p['comp'][name][0] += m['host_wall_seconds']
            p['comp'][name][1] += m['cuda_stream_seconds']
    out = {}
    for name, p in phases.items():
        out[name] = dict(n=p['n'], ms=1000 * p['wall'] / p['n'],
                         comp={c: dict(host=1000 * v[0] / p['n'], cuda=1000 * v[1] / p['n']) for c, v in p['comp'].items()})
    return res, out


def main(prefix):
    report = {}
    for batch in (8, 16):
        base_res, base = load('%s_b%d_c4096_base' % (prefix, batch))
        normal = base['normal']
        cell = dict(base=dict(step_ms=normal['ms'], forward_gpu_ms=normal['comp']['model_forward']['cuda'],
                              other_ms=normal['ms'] - normal['comp']['model_forward']['cuda'],
                              forwards_only_speedup=normal['ms'] / normal['comp']['model_forward']['cuda'],
                              components={c: v for c, v in sorted(normal['comp'].items(), key=lambda kv: -max(kv[1]['host'], kv[1]['cuda'])) if max(v['host'], v['cuda']) > .05}))
        for label in ('full6', 's206'):
            res, ph = load('%s_b%d_c4096_%s' % (prefix, batch, label))
            k = res['unit']['k']
            rounds = ph['verify']['n']
            draft_fwd = ph['draft']['comp']['model_forward']['cuda']
            verify_fwd = ph['verify']['comp']['model_forward']['cuda']
            round_ms = k * ph['draft']['ms'] + ph['verify']['ms'] + ph['stall']['ms']
            forwards = k * draft_fwd + verify_fwd
            per_round = defaultdict(lambda: dict(host=0., cuda=0.))
            for phase, mult in (('draft', k), ('verify', 1), ('stall', 1)):
                for c, v in ph[phase]['comp'].items():
                    per_round[c]['host'] += mult * v['host']
                    per_round[c]['cuda'] += mult * v['cuda']
            cell[label] = dict(k=k, rounds=rounds, E_R=res['E_R'], draft_step_ms=ph['draft']['ms'], verify_enqueue_ms=ph['verify']['ms'], stall_ms=ph['stall']['ms'],
                               round_ms=round_ms, draft_forward_gpu_ms=draft_fwd, verify_forward_gpu_ms=verify_fwd, forwards_gpu_ms=forwards,
                               other_ms=round_ms - forwards, forwards_only_speedup=round_ms / forwards,
                               per_round_components={c: v for c, v in sorted(per_round.items(), key=lambda kv: -max(kv[1]['host'], kv[1]['cuda'])) if max(v['host'], v['cuda']) > .1},
                               stall_components={c: v for c, v in sorted(ph['stall']['comp'].items(), key=lambda kv: -max(kv[1]['host'], kv[1]['cuda'])) if max(v['host'], v['cuda']) > .05})
        report['b%d_c4096' % batch] = cell
    (ROOT / (prefix + '_budget.json')).write_text(json.dumps(report, indent=1) + '\n')
    for cellname, cell in report.items():
        b = cell['base']
        print(cellname, 'base step %.2f fwd %.2f other %.2f bound %.3f' % (b['step_ms'], b['forward_gpu_ms'], b['other_ms'], b['forwards_only_speedup']))
        for label in ('full6', 's206'):
            c = cell[label]
            print('  %s round %.2f (draft %.2f x%d, verify %.2f, stall %.2f) fwd %.2f (draft %.2f, verify %.2f) other %.2f bound %.3f' % (
                label, c['round_ms'], c['draft_step_ms'], c['k'], c['verify_enqueue_ms'], c['stall_ms'], c['forwards_gpu_ms'], c['draft_forward_gpu_ms'], c['verify_forward_gpu_ms'], c['other_ms'], c['forwards_only_speedup']))
            print('     per round: ' + ', '.join('%s %.2f/%.2f' % (n, v['host'], v['cuda']) for n, v in c['per_round_components'].items()))
            print('     stall: ' + ', '.join('%s %.2f/%.2f' % (n, v['host'], v['cuda']) for n, v in c['stall_components'].items()))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'prof')
