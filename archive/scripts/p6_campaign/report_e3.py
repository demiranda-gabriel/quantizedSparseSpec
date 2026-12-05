"""P6 E3 tables from adaptive-engine runs. Usage: report_e3.py NAME PREFIX [PREFIX...]  (python 3.6+; json only)."""
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def load(prefixes):
    rows = []
    for parent in sorted(ROOT.iterdir()):
        if not parent.name.startswith(prefixes) or not (parent / 'DONE').is_file():
            continue
        r = json.loads((parent / 'adaptive/result.json').read_text())
        plan = json.loads((parent / 'plan.json').read_text())
        if r['configuration'] != plan['config'] or r['fingerprint'] != plan['fingerprint'] or not r['target_weights_unchanged'] or r['integration_gate']['status'] != 'PASS':
            raise ValueError('Incomplete producer evidence for ' + parent.name)
        cfg = r['configuration']
        m = re.match(r'(.*)_r(\d+)_([a-z0-9]+)$', parent.name)
        c = cfg['controller']
        label = c['setting'] if c['type'] == 'fixed' else c['type']
        iters = {}
        for line in (parent / 'adaptive/iterations.jsonl').open():
            it = json.loads(line)
            e = iters.setdefault(it['phase'], [0, 0.])
            e[0] += 1
            e[1] += it['wall_seconds']
        rows.append(dict(run=parent.name, group=m.group(1), repeat=int(m.group(2)), label=m.group(3), trace=cfg['trace_name'], controller=label,
                         timing_only=cfg['timing_only'], profile=cfg['profile_components'], tps=r['tokens_per_second'], seconds=r['seconds'], tokens=r['output_tokens'],
                         requests=r['requests'], eos=r['eos'], capped=r['capped'], E_R=r['E_R'], switches=r['switches'], transitional=r['transitional_rounds'],
                         by_setting=r['by_setting'], rounds_by_setting=r['rounds_by_setting'], occupancy=r['occupancy_seconds'], latency=r['latency'],
                         correct=(r['accuracy'] or {}).get('correct'), token_digest=r['token_digest'], kv_capacity=r['kv_capacity'],
                         charged=r['charged_resources']['total'], banks=r['role_graph_banks'], target_fp=r['target_weight_content_fingerprint'],
                         prefill_seconds=iters.get('prefill', [0, 0.])[1], prefill_iterations=iters.get('prefill', [0, 0.])[0],
                         phase_ms={k: round(1000 * v[1] / v[0], 3) for k, v in iters.items()}, graph_tokens=r['graph_tokens']))
    for row in rows:
        peers = [o for o in rows if o['group'] == row['group'] and o['repeat'] == row['repeat']]
        if len({(o['kv_capacity'], o['charged'], o['target_fp'], json.dumps(o['banks'], sort_keys=True), o['trace']) for o in peers}) != 1:
            raise ValueError('Arms of one cohort differ in resources, graph banks or trace: ' + row['group'])
        off = [o for o in peers if o['controller'] == 'off']
        fixed = [o for o in peers if o['controller'] not in ('table', 'schedule')]
        row['vs_off'] = row['tps'] / off[0]['tps'] if off else None
        best = max(fixed, key=lambda o: o['tps']) if fixed else None
        row['best_fixed'] = best['controller'] if best else None
        row['vs_best_fixed'] = row['tps'] / best['tps'] if best else None
        same = [o for o in rows if o['group'] == row['group'] and o['label'] == row['label'] and o is not row]
        row['repeat_token_equality'] = ('PASS' if all(o['token_digest'] == row['token_digest'] for o in same) else 'FAIL') if same else 'unmeasured (single run)'
    return rows


def table(rows):
    f = lambda v, n=2: '—' if v is None else ('%.' + str(n) + 'f') % v
    lines = ['| Trace | Run | Controller | Tok/s | Seconds | vs off | vs best fixed (which) | E[R] | Capped | Switches (transitional rounds) | Prefill s | Repeat token equality |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append('| %s | %s | %s | %s | %s | %s | %s (%s) | %s | %d/%d | %d (%d) | %s | %s |' % (
            r['trace'], r['run'], r['controller'], f(r['tps']), f(r['seconds']), f(r['vs_off'], 3), f(r['vs_best_fixed'], 3), r['best_fixed'],
            f(r['E_R'], 3), r['capped'], r['requests'], r['switches'], r['transitional'], f(r['prefill_seconds']), r['repeat_token_equality']))
    return lines


if __name__ == '__main__':
    name = sys.argv[1]
    rows = load(tuple(sys.argv[2:]))
    (ROOT / (name + '_report.json')).write_text(json.dumps(rows, indent=1) + '\n')
    (ROOT / (name + '_report.md')).write_text('\n'.join(table(rows)) + '\n')
    print('\n'.join(table(rows)))
