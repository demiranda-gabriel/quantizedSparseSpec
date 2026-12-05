"""P6 E1/E2 tables: every measured run with its contemporaneous base, validation columns as in p5_report.json. CPU only."""
import hashlib
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'code_astra_closeout/scripts'))
from analyze_sparse_replay import replay


def read(path):
    return json.loads(Path(path).read_text())


def token_digest(records):
    h = hashlib.sha256()
    count = 0
    for line in records.read_text().splitlines():
        r = json.loads(line)
        h.update(json.dumps([r['entry'], r['output_ids'], r['finish_reason']], sort_keys=True, separators=(',', ':')).encode() + b'\n')
        count += len(r['output_ids'])
    return h.hexdigest(), count


def validation(name):
    v = ROOT / 'validation' / name
    if not (v / 'TRACE_COMPLETE').exists():
        return None
    cache = v / 'validation.json'
    if cache.exists():
        return read(cache)
    counts = replay(v)
    cases = [read(f) for f in sorted((v / 'held_state/cases').glob('*/result.json'))]
    if len(cases) != 4:
        raise ValueError('Expected four held VERIFY states in ' + name)
    held = {}
    for kind in ('normal_matched', 'normal_single'):
        rows = [r for case in cases for r in case['rows'] if r['comparison'] == kind]
        held[kind] = dict(exact=sum(r['bitwise_equal'] for r in rows), total=len(rows))
    trace = read(v / 'trace_result.json')
    value = dict(cpu_replay=counts, held_state=held, start_round=trace['start_batch_round'], window=trace['rounds'])
    cache.write_text(json.dumps(value, indent=1) + '\n')
    return value


def acceptance(rounds_path, k):
    reached = [0] * k
    accepted = [0] * k
    for line in rounds_path.read_text().splitlines():
        e = json.loads(line)
        f = e['first_reject']
        for i in range(k):
            if f >= i:
                reached[i] += 1
                accepted[i] += f > i
    return [a / r if r else None for a, r in zip(accepted, reached)]


def implied_alpha(er, k):
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        value = k + 1 if mid == 1 else (1 - mid ** (k + 1)) / (1 - mid)
        lo, hi = (mid, hi) if value < er else (lo, mid)
    return (lo + hi) / 2


def main(prefixes):
    runs = {}
    for parent in sorted(ROOT.iterdir()):
        if not parent.name.startswith(prefixes) or not (parent / 'DONE').is_file():
            continue
        for path in parent.glob('b*_*/result.json'):
            r = read(path)
            plan = read(parent / 'plan.json')
            if r['status'] != 'measured':
                runs[parent.name] = dict(run=parent.name, status=r['status'], reason=r.get('reason'))
                continue
            if r['configuration'] != plan['config'] or r['fingerprint'] != plan['fingerprint'] or not r['target_weights_unchanged'] or r['integration_gate']['status'] != 'PASS':
                raise ValueError('Incomplete producer evidence for ' + parent.name)
            if r['configuration']['profile_components']:
                kind = 'profile (not a timing claim)'
            else:
                kind = 'timing'
            digest, count = token_digest(path.with_name('records.jsonl'))
            if count != r['output_tokens']:
                raise ValueError('Token count differs for ' + parent.name)
            unit = r['unit']
            acc = r['accuracy']
            m = re.match(r'(.*)_r(\d+)_([a-z0-9]+)$', parent.name)
            row = dict(run=parent.name, group=m.group(1), repeat=int(m.group(2)), label=m.group(3), kind=kind, arm=unit['arm'], k=unit['k'] if unit['arm'] != 'bf16_full' else None,
                       batch=unit['batch'], cap=acc['cap'], workload=Path(r['configuration']['workload_path']).name, temperature=r['configuration']['sampling']['temperature'],
                       all_tps=r['output_tokens_per_second'], scored_tps=r['scored_output_tokens_per_second'], E_R=r['E_R'],
                       proposal_acceptance=r['proposal_acceptance'], capped=acc['truncated'], eos=acc['eos_finished'], correct=acc['correct'], scored=acc['total'],
                       seconds=r['seconds'], kv_capacity=r['kv_capacity'], charged=r['charged_resources']['total'], target_fp=r['target_weight_content_fingerprint'],
                       token_digest=digest, context_median=r['context']['median'] if r.get('context') else None)
            if unit['arm'] != 'bf16_full':
                row['acceptance_by_position'] = acceptance(path.with_name('rounds.jsonl'), unit['k'])
                row['implied_alpha'] = implied_alpha(r['E_R'], unit['k'])
            runs[parent.name] = row
    rows = []
    for name, row in runs.items():
        if 'all_tps' not in row:
            rows.append(row)
            continue
        base = runs.get(f"{row['group']}_r{row['repeat']}_base")
        if base and 'all_tps' in base:
            if (base['kv_capacity'], base['charged'], base['target_fp'], base['batch'], base['cap'], base['workload']) != (row['kv_capacity'], row['charged'], row['target_fp'], row['batch'], row['cap'], row['workload']):
                raise ValueError('Base differs in resources or workload for ' + name)
            row.update(base=base['run'], all_ratio=row['all_tps'] / base['all_tps'], scored_ratio=row['scored_tps'] / base['scored_tps'])
        else:
            row.update(base=None, all_ratio=None, scored_ratio=None)
        peers = [o for o in runs.values() if o is not row and 'all_tps' in o and o['group'] == row['group'] and o['label'] == row['label'] and o['kind'] == row['kind']]
        if row['arm'] in ('bf16_full', 'w4_full'):
            row['token_equality'] = ('PASS' if all(o['token_digest'] == row['token_digest'] for o in peers) else 'FAIL') if peers else 'unmeasured (single run)'
            row['cpu_replay'] = row['held'] = '—'
        else:
            row['token_equality'] = ('PASS' if all(o['token_digest'] == row['token_digest'] for o in peers) else 'FAIL (expected: top-k tie order)') if peers else 'unmeasured (single run)'
            v = validation(name)
            if v:
                c = v['cpu_replay']
                row['cpu_replay'] = f"PASS {c['proposal']} / {c['correction_or_bonus']}"
                h = v['held_state']
                row['held'] = f"{h['normal_matched']['exact']} of {h['normal_matched']['total']} / {h['normal_single']['exact']} of {h['normal_single']['total']}"
            else:
                row['cpu_replay'] = row['held'] = 'pending'
        rows.append(row)
    rows.sort(key=lambda r: (r.get('workload', ''), r.get('batch', 0), r.get('cap', 0), r.get('group', ''), r.get('repeat', 0), r['run']))
    return rows


def table(rows):
    f = lambda v, n=2: '—' if v is None else f'{v:.{n}f}'
    lines = ['| Workload | T | B | Cap | Run | Setting | k | All tok/s | Scored tok/s | All/base | Scored/base | E[R] | Capped | Correct / scored | Token equality | CPU replay (proposals / outcomes) | Held matched / single |',
             '|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for r in rows:
        if 'all_tps' not in r:
            lines.append(f"| — | — | — | — | {r['run']} | {r['status']} | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        correct = '—' if r['correct'] is None else f"{r['correct']}/{r['scored']}"
        lines.append(f"| {r['workload'].replace('.json', '')} | {r['temperature']} | {r['batch']} | {r['cap']} | {r['run']}{' (profile)' if r['kind'] != 'timing' else ''} | {r['arm']} | {r['k'] or '—'} | {f(r['all_tps'])} | {f(r['scored_tps'])} | "
                     f"{f(r['all_ratio'], 3)} | {f(r['scored_ratio'], 3)} | {f(r['E_R'], 3)} | {r['capped']}/{r['scored']} | {correct} | {r['token_equality']} | {r['cpu_replay']} | {r['held']} |")
    return lines


if __name__ == '__main__':
    name = sys.argv[1]
    prefixes = tuple(sys.argv[2:])
    rows = main(prefixes)
    (ROOT / f'{name}_report.json').write_text(json.dumps(rows, indent=1) + '\n')
    (ROOT / f'{name}_report.md').write_text('\n'.join(table(rows)) + '\n')
    print(len(rows), 'rows', sum(1 for r in rows if r.get('cpu_replay') == 'pending'), 'validations pending')
