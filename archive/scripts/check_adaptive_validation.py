"""CPU check of an adaptive validation companion (trace_adaptive_replay.py output).

1. Every rejection round in the window is replayed from the recorded p/q supports and uniforms
   (proposal CDF, acceptance prefix, correction or bonus), independently of the engine.
2. Every target-only step is replayed from its recorded target support and uniform.
3. Every held VERIFY state is joined to its round: same requests, same proposals, same committed
   prefix, and the held target supports equal the replay inputs bitwise.
4. Held target rows are compared to matched-shape NORMAL and single-position NORMAL rows.
Results are grouped by setting and by whether the round follows or precedes a switch.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sparse_replay import replay, sample, distribution


def check(root):
    root = Path(root)
    if not (root / 'TRACE_COMPLETE').exists():
        raise ValueError('Incomplete validation companion')
    meta = json.loads((root / 'draws.json').read_text())
    counts = replay(root)
    offs = json.loads((root / 'off_steps.json').read_text())
    off_checked = 0
    for item in offs:
        with np.load(root / f"off{item['step']:04}.npz") as a:
            for row, u in enumerate(item['uniforms']):
                if sample(distribution(a['ti'][row], a['tv'][row]), u) != int(a['tokens'][row]):
                    raise ValueError('Target-only step diverges from its recorded distribution and uniform')
                off_checked += 1
    settings = [m['setting'] for m in meta]
    position = []
    for i, m in enumerate(meta):
        before = i > 0 and (meta[i - 1]['setting'] != m['setting'] or meta[i - 1]['boundary'] != m['boundary'] - 1)
        after = i + 1 < len(meta) and (meta[i + 1]['setting'] != m['setting'] or meta[i + 1]['boundary'] != m['boundary'] + 1)
        position.append('first after switch' if before else ('last before switch' if after else 'interior'))
    held = {}
    joined = 0
    cases = sorted((root / 'held_state/cases').glob('*/result.json')) if (root / 'held_state').exists() else []
    for case_path in cases:
        case = json.loads(case_path.read_text())
        index = case['verify_ordinal']
        m = meta[index]
        scene = case['scene']
        if scene['ids'] != m['requests']:
            raise ValueError('Held request identities differ from the replayed round')
        with np.load(root / f'round{index:03}.npz') as a, np.load(case_path.with_name('verify_supports.npz')) as v:
            proposals = a['proposals']
            b, k = proposals.shape
            queries = np.asarray(scene['query_ids']).reshape(b, k + 1)
            if not np.array_equal(queries[:, 1:], proposals):
                raise ValueError('Held proposals differ')
            ids = np.concatenate([a['pi'], a['bi'][:, None, :]], axis=1)
            probs = np.concatenate([a['pv'], a['bv'][:, None, :]], axis=1)
            offsets, idx, val = v['indptr'], v['indices'], v['probabilities']
            if len(offsets) != b * (k + 1) + 1:
                raise ValueError('Held row count differs')
            for slot in range(b):
                committed = a[f'prefix{slot}']
                history = np.asarray(scene['history_ids'][slot] + [int(queries[slot, 0])])
                if len(committed) and not np.array_equal(committed, history[-len(committed):]):
                    raise ValueError('Held committed prefix differs')
                for q in range(k + 1):
                    row = slot * (k + 1) + q
                    mask = probs[slot, q] > 0
                    lo, hi = offsets[row:row + 2]
                    order = np.argsort(idx[lo:hi])
                    if not (np.array_equal(ids[slot, q, mask], idx[lo:hi][order]) and
                            np.array_equal(probs[slot, q, mask].view(np.uint32), val[lo:hi][order].view(np.uint32))):
                        raise ValueError('Held target support differs from the replay input')
                    joined += 1
        key = f"{m['setting']}{' (transitional)' if m['transitional'] else ''} | {position[index]}"
        entry = held.setdefault(key, dict(states=0, active=[], matched=[0, 0], single=[0, 0], max_tv_single=0.))
        entry['states'] += 1
        entry['active'].append(len(m['requests']))
        for r in case['rows']:
            target = entry['matched'] if r['comparison'] == 'normal_matched' else entry['single']
            target[0] += r['bitwise_equal']
            target[1] += 1
            if r['comparison'] == 'normal_single':
                entry['max_tv_single'] = max(entry['max_tv_single'], r['total_variation'])
    switches = [f"{a} -> {b}" for a, b in zip(settings, settings[1:]) if a != b]
    off_between = sorted({o['boundary'] for o in offs})
    result = dict(status='PASS', rounds=len(meta), cpu_replay=counts, target_only_steps=off_checked, target_only_boundaries=len(off_between),
                  round_settings={s: settings.count(s) for s in sorted(set(settings))}, transitional_rounds=sum(m['transitional'] for m in meta),
                  spec_to_spec_switches=sorted(set(switches)), held_states=len(cases), held_rows_joined_bitwise=joined, held=held,
                  boundaries=json.loads((root / 'window_boundaries.json').read_text()))
    modes = [b['realized'].split(':')[0] for b in result['boundaries']]
    result['mode_switch_directions'] = sorted({f'{a} -> {b}' for a, b in zip(modes, modes[1:]) if a != b})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    a = p.parse_args()
    result = check(a.root)
    (a.root / 'validation.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'boundaries'}, indent=1))
