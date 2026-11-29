"""E3 analysis (json only): forced-switch overhead and the gate on held-out traces.

overhead: forced-schedule run vs its matched no-switch controls at the same fixed load and trace:
   T_pred = sum over settings of tokens produced in that setting / control tokens-per-second of that setting.
gate: table controller vs the fastest fixed setting of the same cohort (same trace, repeat, graph banks, pool), per trace and repeat.
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
LABEL = {'off': 'off', 'full:4': 'full4', 'full:6': 'full6', 'sparse:4': 's204', 'sparse:6': 's206'}


def result(name):
    path = ROOT / name / 'adaptive/result.json'
    return json.loads(path.read_text()) if (ROOT / name / 'DONE').exists() else None


def boundaries(name):
    return [json.loads(line) for line in (ROOT / name / 'adaptive/boundaries.jsonl').open()]


def overhead():
    out = []
    for n in (8, 32):
        for rep in (1, 2):
            forced = result('e3_forced_n%d_r%d_sched' % (n, rep))
            controls = {s: result('e3_cal_n%d_r%d_%s' % (n, rep, label)) for s, label in LABEL.items()}
            if forced is None or any(v is None for v in controls.values()):
                continue
            predicted = sum(v['tokens'] / controls[s]['tokens_per_second'] for s, v in forced['by_setting'].items())
            bs = boundaries('e3_forced_n%d_r%d_sched' % (n, rep))
            # Matched-load comparison: only boundaries at exactly the nominal occupancy, in the forced run and in each control.
            def at_load(rows):
                cells = {}
                for b in rows:
                    if b['active'] == n:
                        cell = cells.setdefault(b['realized'], [0, 0.])
                        cell[0] += b['tokens']
                        cell[1] += b['seconds']
                return cells
            forced_cells = at_load(bs)
            control_rate = {}
            for s, label in LABEL.items():
                cell = at_load(boundaries('e3_cal_n%d_r%d_%s' % (n, rep, label)))[s]
                control_rate[s] = cell[0] / cell[1]
            matched_seconds = sum(c[1] for c in forced_cells.values())
            matched_predicted = sum(c[0] / control_rate[s] for s, c in forced_cells.items())
            first, later = {}, {}
            for prev, cur, nxt in zip([None] + bs[:-1], bs, bs[1:] + [None]):
                if cur['active'] != n or cur['admitted'] or cur['retired']:
                    continue
                key = cur['realized']
                switched = prev is not None and prev['realized'] != cur['realized']
                target = first if switched else later
                entry = target.setdefault(key + (' <- ' + prev['realized'] if switched else ''), [0, 0.])
                entry[0] += 1
                entry[1] += cur['seconds']
            directions = {}
            for key, (count, seconds) in sorted(first.items()):
                setting = key.split(' <- ')[0]
                if setting in later and later[setting][0]:
                    steady = later[setting][1] / later[setting][0]
                    directions[key] = dict(rounds=count, first_round_ms=1000 * seconds / count, steady_round_ms=1000 * steady, extra_ms=1000 * (seconds / count - steady))
            out.append(dict(load=n, repeat=rep, matched_load_seconds=matched_seconds, matched_load_predicted_seconds=matched_predicted,
                            matched_load_overhead_fraction=matched_seconds / matched_predicted - 1, control_rate_at_load=control_rate,
                            forced_seconds=forced['seconds'], predicted_seconds=predicted, overhead_fraction=forced['seconds'] / predicted - 1,
                            switches=forced['switches'], transitional_rounds=forced['transitional_rounds'],
                            seconds_per_switch=(forced['seconds'] - predicted) / forced['switches'], forced_tps=forced['tokens_per_second'],
                            control_tps={s: v['tokens_per_second'] for s, v in controls.items()}, tokens_by_setting={s: v['tokens'] for s, v in forced['by_setting'].items()},
                            first_round_after_switch=directions,
                            note='Off boundaries are 16 steps long, so "first round" for off is a 16-step block including the drain; '
                                 'a switch to sparse is preceded by a transitional full-attention round, counted under full.'))
    return out


def gate(threshold=.05):
    out = []
    for trace in ('eval_a', 'eval_b'):
        for rep in (1, 2):
            arms = {s: result('e3_%s_r%d_%s' % (trace, rep, label)) for s, label in LABEL.items()}
            table = result('e3_%s_r%d_table' % (trace, rep))
            if table is None or any(v is None for v in arms.values()):
                continue
            best = max(arms, key=lambda s: arms[s]['tokens_per_second'])
            identity = {json.dumps([r['kv_capacity'], r['charged_resources'], r['role_graph_banks'], r['configuration']['trace_fingerprint']], sort_keys=True) for r in [table, *arms.values()]}
            if len(identity) != 1:
                raise ValueError('Gate arms differ in pool, charge, graph banks or trace')
            # Per-load oracle from the fixed arms of this cohort (headroom with perfect prediction and free switching).
            rates = {}
            for s, label in LABEL.items():
                for b in boundaries('e3_%s_r%d_%s' % (trace, rep, label)):
                    cell = rates.setdefault(b['active'], {}).setdefault(s, [0, 0.])
                    cell[0] += b['tokens']
                    cell[1] += b['seconds']
            best_cells = rates
            ref = {a: cells[best] for a, cells in best_cells.items() if best in cells}
            oracle_time = 0.
            for active, (tokens, seconds) in ref.items():
                candidates = [c[0] / c[1] for c in best_cells[active].values() if c[1] > 0 and c[0] > 0]
                oracle_time += tokens / max(candidates) if candidates and tokens else seconds
            fixed_time = sum(seconds for tokens, seconds in ref.values())
            g = table['tokens_per_second'] / arms[best]['tokens_per_second'] - 1
            out.append(dict(trace=trace, repeat=rep, table_tps=table['tokens_per_second'], table_seconds=table['seconds'],
                            fixed_tps={s: v['tokens_per_second'] for s, v in arms.items()}, fixed_seconds={s: v['seconds'] for s, v in arms.items()},
                            best_fixed=best, G=g, passes=g >= threshold, table_switches=table['switches'], table_transitional=table['transitional_rounds'],
                            table_by_setting={s: dict(seconds=v['seconds'], tokens=v['tokens']) for s, v in table['by_setting'].items()},
                            oracle_headroom_H=fixed_time / oracle_time - 1,
                            headroom_note='H = boundary time of the best fixed arm / time if each occupancy level ran at the best fixed-arm rate observed at that level in this cohort; '
                                          'includes prefill inside boundaries; perfect prediction, free switching.',
                            tokens={'table': table['output_tokens'], **{s: v['output_tokens'] for s, v in arms.items()}},
                            capped={'table': table['capped'], **{s: v['capped'] for s, v in arms.items()}}))
    verdict = None
    if len(out) == 4:
        verdict = 'PASS' if all(r['passes'] for r in out) else 'FAIL'
    return dict(threshold=threshold, rows=out, verdict=verdict)


if __name__ == '__main__':
    what = sys.argv[1]
    value = overhead() if what == 'overhead' else gate()
    (ROOT / ('e3_%s.json' % what)).write_text(json.dumps(value, indent=1) + '\n')
    print(json.dumps(value, indent=1))
