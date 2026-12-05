"""P7 tables: Task 1 (fair request loading) and Task 2 (before/after engine). CPU only.

Copy next to the results (results/P7_perf/) and run: report.py t1 | report.py t2
Every ratio uses the base of the same cohort (same batch, cap, repeat and, for Task 2, the same engine side).
"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'code_p7_perf/scripts'))
from analyze_sparse_replay import replay
P5 = PROJECT / 'results/P5_astra'
P6 = PROJECT / 'results/P6_astra'
LABELS = dict(base='base', full4='4-bit alone k4', full6='4-bit alone k6', s204='4-bit + sparse 20% k4', s206='4-bit + sparse 20% k6')
ORDER = ['base', 'full4', 'full6', 's204', 's206']


def read(path):
    return json.loads(Path(path).read_text())


def token_digest(records):
    h = hashlib.sha256()
    for line in records.read_text().splitlines():
        r = json.loads(line)
        h.update(json.dumps([r['entry'], r['output_ids'], r['finish_reason']], sort_keys=True, separators=(',', ':')).encode() + b'\n')
    return h.hexdigest()


def measure(run):
    """Timing facts of one finished run directory, or None."""
    run = Path(run)
    if not (run / 'DONE').is_file():
        return None
    path = next(run.glob('b*_*/result.json'))
    r = read(path)
    plan = read(run / 'plan.json')
    if r['status'] != 'measured':
        return dict(status=r['status'], reason=r.get('reason'))
    if r['configuration'] != plan['config'] or r['fingerprint'] != plan['fingerprint'] or not r['target_weights_unchanged'] or r['integration_gate']['status'] != 'PASS':
        raise ValueError('Incomplete producer evidence for ' + run.name)
    prefill = steps = 0.
    for line in (path.parent / 'iterations.jsonl').open():
        row = json.loads(line)
        if row['phase'] == 'prefill':
            prefill += row['wall_seconds']
            steps += 1
    return dict(status='measured', tok_s=r['output_tokens_per_second'], scored_tok_s=r['scored_output_tokens_per_second'], seconds=r['seconds'],
                tokens=r['output_tokens'], E_R=r['E_R'], prefill_share=prefill / r['seconds'], prefill_steps=int(steps),
                decode_only_tok_s=r['output_tokens'] / (r['seconds'] - prefill), timing_only=r['configuration']['timing_only'],
                profile=r['configuration']['profile_components'], refill_policy=r['configuration'].get('refill_policy', 'original_256_per_batch'),
                kv_capacity=r['kv_capacity'], charged=r['charged_resources']['total'], target_fp=r['target_weight_content_fingerprint'],
                digest=token_digest(path.parent / 'records.jsonl'), capped=r['accuracy']['truncated'], scored=r['accuracy']['total'],
                fast_path_checks=r.get('fast_path_reference_checks'), q_sentinel=r['q_sentinel'].get('status'), sentinel_rounds=r['q_sentinel'].get('checked_request_rounds'))


def validation(name):
    v = ROOT / 'validation' / name
    if not (v / 'TRACE_COMPLETE').exists():
        return None
    cache = v / 'validation.json'
    if cache.exists():
        return read(cache)
    try:
        counts = replay(v)
        cases = [read(f) for f in sorted((v / 'held_state/cases').glob('*/result.json'))]
        held = {}
        for kind in ('normal_matched', 'normal_single'):
            rows = [r for case in cases for r in case['rows'] if r['comparison'] == kind]
            held[kind] = dict(exact=sum(r['bitwise_equal'] for r in rows), total=len(rows))
        ok = len(cases) == 4 and held['normal_matched']['exact'] == held['normal_matched']['total'] > 0
        value = dict(status='PASS' if ok else 'FAIL', cpu_replay=counts, held_state=held, held_cases=len(cases))
    except Exception as exc:
        value = dict(status='FAIL', error=repr(exc))
    cache.write_text(json.dumps(value, indent=1) + '\n')
    return value


def validation_text(v):
    if v is None:
        return 'companion pending'
    if v['status'] != 'PASS':
        return 'companion FAIL: ' + v.get('error', 'held-state mismatch')
    c, h = v['cpu_replay'], v['held_state']
    return 'companion PASS: CPU replay %d proposals / %d outcomes; held state %d of %d matched-width rows equal' % (
        c['proposal'], c['correction_or_bonus'], h['normal_matched']['exact'], h['normal_matched']['total'])


def old_run(batch, cap, rep, label):
    """The same cell in the original harness (256 // batch refill chunk), with its own base."""
    p5 = dict(base='base', full4='fullk4', full6='fullk6', s204='s20k4', s206='s20k6')
    if cap == 1024 and batch in (16, 32):
        return P5 / ('short_b%d_c1024_r%d_%s' % (batch, rep, p5[label])), P5 / ('short_b%d_c1024_r%d_base' % (batch, rep))
    if cap == 4096 and batch in (8, 16):
        return P5 / ('head_b%d_c4096_r%d_%s' % (batch, rep, p5[label])), P5 / ('head_b%d_c4096_r%d_base' % (batch, rep))
    if cap == 2048 and batch == 24:
        return P6 / ('e1_math_b24_c2048_r%d_%s' % (rep, label)), P6 / ('e1_math_b24_c2048_r%d_base' % rep)
    if cap == 2048 and batch == 16:
        group = 'e1_math_b16_c2048_k6' if label in ('full6', 's206') else 'e1_math_b16_c2048'
        return P6 / ('%s_r%d_%s' % (group, rep, label)), P6 / ('%s_r%d_base' % (group, rep))
    return None, None


def same_resources(a, b, name):
    if (a['kv_capacity'], a['charged'], a['target_fp']) != (b['kv_capacity'], b['charged'], b['target_fp']):
        raise ValueError('Base differs in resources for ' + name)


def pair(values, fmt):
    return ' / '.join('—' if v is None else fmt % v for v in values)


def t1():
    rows = []
    cells = ((16, 1024), (24, 1024), (32, 1024), (16, 2048), (24, 2048), (8, 4096), (16, 4096))
    digests = defaultdict(dict)
    for batch, cap in cells:
        for rep in (1, 2):
            base = measure(ROOT / ('t1_b%d_c%d_r%d_base' % (batch, cap, rep)))
            for label in ORDER:
                name = 't1_b%d_c%d_r%d_%s' % (batch, cap, rep, label)
                m = measure(ROOT / name)
                if m is None or m['status'] != 'measured':
                    rows.append(dict(run=name, batch=batch, cap=cap, arm=LABELS[label], k=None if label == 'base' else int(label[-1]), repeat=rep,
                                     tok_s=None, ratio_to_base=None, prefill_share=None, validation='not measured' if m is None else m['status']))
                    continue
                if m['refill_policy'] == 'original_256_per_batch' or not m['timing_only'] or m['profile']:
                    raise ValueError('Not a fair-refill timing run: ' + name)
                row = dict(run=name, batch=batch, cap=cap, arm=LABELS[label], k=None if label == 'base' else int(label[-1]), repeat=rep, tok_s=m['tok_s'],
                           scored_tok_s=m['scored_tok_s'], ratio_to_base=None, scored_ratio_to_base=None, prefill_share=m['prefill_share'],
                           prefill_steps=m['prefill_steps'], decode_only_tok_s=m['decode_only_tok_s'], E_R=m['E_R'], capped=m['capped'], seconds=m['seconds'], base_run=None)
                if base and base['status'] == 'measured':
                    same_resources(base, m, name)
                    row.update(ratio_to_base=m['tok_s'] / base['tok_s'], scored_ratio_to_base=m['scored_tok_s'] / base['scored_tok_s'],
                               decode_only_ratio=m['decode_only_tok_s'] / base['decode_only_tok_s'], base_run='t1_b%d_c%d_r%d_base' % (batch, cap, rep))
                old, old_base = old_run(batch, cap, rep, label)
                om = measure(old) if old else None
                ob = measure(old_base) if old_base else None
                if om and om['status'] == 'measured' and ob and ob['status'] == 'measured':
                    row.update(old_run=old.name, old_tok_s=om['tok_s'], old_ratio_to_base=om['tok_s'] / ob['tok_s'], old_prefill_share=om['prefill_share'])
                else:
                    row.update(old_run=None, old_tok_s=None, old_ratio_to_base=None, old_prefill_share=None)
                digests[(batch, cap, label)][rep] = m['digest']
                row['_label'] = label
                rows.append(row)
    dense = sparse = dense_ok = sparse_ok = 0
    for row in rows:
        if row['tok_s'] is None:
            continue
        label = row.pop('_label')
        if label in ('base', 'full4', 'full6'):
            d = digests[(row['batch'], row['cap'], label)]
            if len(d) == 2:
                equal = d[1] == d[2]
                row['validation'] = 'repeat pair token-equal: ' + ('PASS' if equal else 'FAIL')
                if row['repeat'] == 1:
                    dense += 1
                    dense_ok += equal
            else:
                row['validation'] = 'single repeat'
        else:
            v = validation(row['run'])
            row['validation'] = validation_text(v)
            if v is not None:
                sparse += 1
                sparse_ok += v['status'] == 'PASS'
    summary = dict(dense_repeat_pairs=dense, dense_repeat_pairs_token_equal=dense_ok, sparse_companions=sparse, sparse_companions_pass=sparse_ok,
                   not_fitting=[dict(batch=32, cap=2048, reason='KV pool: 73,664-73,792 pages needed, 72,654 available (P6 measurement); not run')])
    (ROOT / 't1_report.json').write_text(json.dumps(dict(rows=rows, summary=summary,
        scope='Qwen3-8B, one A100, math workload, main benchmark with --refill-chunk-per-event, timing mode, two repeats, base inside every cohort. old_* = the same cell in the original harness (256 // batch refill chunk; P5/P6 runs) with its own base.'), indent=1) + '\n')
    lines = ['# P7 Task 1: fair request loading in the main benchmark', '',
             'Qwen3-8B, one A100, math workload, timing mode. New = `--refill-chunk-per-event` (prefill chunk = batch query budget // requests admitted in that refill event, same for every arm). '
             'Old = original harness (chunk = 256 // batch for every refill), from the P5/P6 runs of the same cell. Values are repeat 1 / repeat 2; every ratio uses the base of its own cohort.', '',
             '| B | Cap | Setting | New tok/s | New ratio to base | New prefill share | Old tok/s | Old ratio to base | Old prefill share | Validation |',
             '|---:|---:|---|---:|---:|---:|---:|---:|---:|---|']
    for batch, cap in cells:
        for label in ORDER:
            rs = [r for r in rows if r['batch'] == batch and r['cap'] == cap and r['arm'] == LABELS[label]]
            get = lambda key: [r.get(key) for r in rs]
            checks = sorted({r['validation'] for r in rs})
            lines.append('| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (batch, cap, LABELS[label], pair(get('tok_s'), '%.0f'), pair(get('ratio_to_base'), '%.3f'),
                         pair([None if v is None else 100 * v for v in get('prefill_share')], '%.1f%%'), pair(get('old_tok_s'), '%.0f'), pair(get('old_ratio_to_base'), '%.3f'),
                         pair([None if v is None else 100 * v for v in get('old_prefill_share')], '%.1f%%'), '; '.join(checks)))
    lines += ['', 'Batch 32 at cap 2,048 does not fit the matched KV pool (73,664-73,792 pages needed, 72,654 available) and was not run. '
              'Batch 24 at cap 1,024 and 4-bit alone k4 at cap 4,096 have no old-harness run.', '',
              'Validation: %d of %d dense repeat pairs (base, 4-bit alone k4/k6) token-equal; %d of %d sparse companions PASS (CPU decision replay of 16 rounds + held-state audit at 4 VERIFY states).' % (
                  dense_ok, dense, sparse_ok, sparse), '']
    (ROOT / 't1_report.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


def t2(tag='t2'):
    rows = []
    cells = ((8, 4096), (16, 4096), (32, 1024))
    digest = {}
    for batch, cap in cells:
        for rep in (1, 2):
            base = {side: measure(ROOT / ('%s_b%d_c%d_r%d_%s_base' % (tag, batch, cap, rep, side))) for side in ('pre', 'post')}
            for label in ORDER:
                if cap != 4096 and label in ('full4', 's204'):
                    continue
                for side in ('pre', 'post'):
                    name = '%s_b%d_c%d_r%d_%s_%s' % (tag, batch, cap, rep, side, label)
                    m = measure(ROOT / name)
                    row = dict(run=name, batch=batch, cap=cap, arm=LABELS[label], k=None if label == 'base' else int(label[-1]), repeat=rep, engine=side)
                    if m is None or m['status'] != 'measured':
                        row.update(tok_s=None, status='not measured' if m is None else m['status'])
                        rows.append(row)
                        continue
                    if not m['timing_only'] or m['profile']:
                        raise ValueError('Not a timing run: ' + name)
                    b = base[side]
                    row.update(tok_s=m['tok_s'], scored_tok_s=m['scored_tok_s'], E_R=m['E_R'], prefill_share=m['prefill_share'], seconds=m['seconds'], tokens=m['tokens'],
                               ratio_to_base=m['tok_s'] / b['tok_s'] if b and b['status'] == 'measured' else None, _label=label)
                    if b and b['status'] == 'measured':
                        same_resources(b, m, name)
                    digest[(batch, cap, rep, side, label)] = m['digest']
                    rows.append(row)
    identical = total_identical = companions = companions_ok = 0
    for row in rows:
        if row.get('tok_s') is None:
            continue
        label = row.pop('_label')
        key = (row['batch'], row['cap'], row['repeat'])
        other = next((r for r in rows if r.get('tok_s') is not None and (r['batch'], r['cap'], r['repeat'], r['arm']) == (*key, row['arm']) and r['engine'] != row['engine']), None)
        if row['engine'] == 'post' and other:
            row['gain_over_pre'] = row['tok_s'] / other['tok_s'] - 1
        if label in ('base', 'full4', 'full6'):
            d = [digest.get((*key, side, label)) for side in ('pre', 'post')]
            peers = [digest.get((row['batch'], row['cap'], r, s, label)) for r in (1, 2) for s in ('pre', 'post')]
            if all(peers):
                row['validation'] = 'tokens identical across both engines and both repeats: ' + ('PASS' if len(set(peers)) == 1 else 'FAIL')
                if row['engine'] == 'post' and row['repeat'] == 1:
                    total_identical += 1
                    identical += len(set(peers)) == 1
            elif all(d):
                row['validation'] = 'tokens identical pre vs post: ' + ('PASS' if d[0] == d[1] else 'FAIL')
            else:
                row['validation'] = 'pending'
        elif row['engine'] == 'post':
            v = validation(row['run'])
            row['validation'] = validation_text(v)
            if v is not None:
                companions += 1
                companions_ok += v['status'] == 'PASS'
        else:
            row['validation'] = 'pre-change sparse engine: companions in Task 1'
    summary = dict(dense_groups=total_identical, dense_groups_token_identical=identical, post_sparse_companions=companions, post_sparse_companions_pass=companions_ok)
    table = []
    for batch, cap in cells:
        for label in ORDER:
            rs = [r for r in rows if r['batch'] == batch and r['cap'] == cap and r['arm'] == LABELS[label] and r.get('tok_s') is not None]
            if not rs:
                continue
            get = lambda side, key: [next((r.get(key) for r in rs if r['engine'] == side and r['repeat'] == rep), None) for rep in (1, 2)]
            gains = get('post', 'gain_over_pre')
            table.append(dict(batch=batch, cap=cap, arm=LABELS[label], pre_tok_s=get('pre', 'tok_s'), post_tok_s=get('post', 'tok_s'), gain_over_pre=gains,
                              pre_ratio_to_base=get('pre', 'ratio_to_base'), post_ratio_to_base=get('post', 'ratio_to_base'),
                              meets_5_percent=None if None in gains else all(g >= .05 for g in gains),
                              validation=sorted({r['validation'] for r in rs if r['engine'] == 'post'})))
    extra = {}
    for name in ('prof_budget.json', 'prof2_budget.json'):
        if (ROOT / name).exists():
            extra[name[:-5]] = read(ROOT / name)
    (ROOT / (tag + '_report.json')).write_text(json.dumps(dict(rows=rows, table=table, summary=summary, budgets=extra,
        scope='Qwen3-8B, one A100, math workload, --refill-chunk-per-event, timing mode. pre = engine before the Task 2 changes, post = after; both in the same cohort, order reversed in repeat 2; ratio to base uses the base of the same engine side.'), indent=1) + '\n')
    lines = ['| B | Cap | Setting | Pre tok/s | Post tok/s | Gain | Pre ratio to base | Post ratio to base | >= 5% | Validation |', '|---:|---:|---|---:|---:|---:|---:|---:|---|---|']
    for t in table:
        lines.append('| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (t['batch'], t['cap'], t['arm'], pair(t['pre_tok_s'], '%.0f'), pair(t['post_tok_s'], '%.0f'),
                     pair([None if g is None else 100 * g for g in t['gain_over_pre']], '%+.1f%%'), pair(t['pre_ratio_to_base'], '%.3f'), pair(t['post_ratio_to_base'], '%.3f'),
                     {True: 'yes', False: 'no', None: '—'}[t['meets_5_percent']], '; '.join(t['validation'])))
    (ROOT / (tag + '_table.md')).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(summary)


if __name__ == '__main__':
    {'t1': t1, 't2': t2}[sys.argv[1]](*sys.argv[2:])
