"""Publish portable P5 timing rows with matched BF16 controls and validation provenance."""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def measured(root):
    runs = {}
    parents = [*root.iterdir(), *(root / 'dense_repeat').glob('*')]
    for parent in sorted(parents):
        if not (parent / 'DONE').is_file():
            continue
        for path in parent.glob('b*_*/result.json'):
            result = read(path)
            if result['status'] != 'measured':
                continue
            plan = read(parent / 'plan.json')
            cfg, unit = result['configuration'], result['unit']
            if (cfg != plan['config'] or result['fingerprint'] != plan['fingerprint']
                    or unit not in plan['units'] or not result['target_weights_unchanged']
                    or result['integration_gate']['status'] != 'PASS'):
                raise ValueError(f'Incomplete producer evidence for {parent.name}')
            records = path.with_name('records.jsonl').read_bytes()
            if sha(records) != result['records_sha256']:
                raise ValueError(f'Changed records for {parent.name}')
            token_digest = hashlib.sha256()
            count = 0
            for line in records.splitlines():
                record = json.loads(line)
                payload = [record['entry'], record['output_ids'], record['finish_reason']]
                token_digest.update(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode() + b'\n')
                count += len(record['output_ids'])
            if count != result['output_tokens'] or parent.name in runs:
                raise ValueError(f'Wrong token count or duplicate run {parent.name}')
            runs[parent.name] = (result, token_digest.hexdigest(), sha(path.read_bytes()))
    return runs


def geometry(result):
    cfg = result['configuration']
    return (cfg['model_revision'], cfg['workload_fingerprint'], result['unit']['batch'],
            result['accuracy']['cap'], result['target_weight_content_fingerprint'], result['kv_capacity'],
            result['gpu_total_bytes'], json.dumps(result['charged_resources'], sort_keys=True),
            json.dumps(cfg['sampling'], sort_keys=True))


def identity(result):
    cfg, unit = result['configuration'], result['unit']
    return (*geometry(result), unit['arm'], unit['k'], tuple(result['role_graph_banks']['target']),
            cfg.get('budget_policy'), cfg['budget'] if unit['arm'].endswith('_sparse') else None)


def utc(value):
    # HQ returns nanoseconds; datetime arithmetic has microsecond precision.
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def allocations(root):
    spans = {}
    for item in read(root / 'hq_allocations.json').values():
        if item.get('state') != 'finished' or not item.get('finished_at'):
            continue
        name = item['name'].removeprefix('astra_p5_')
        interval = utc(item['started_at']), utc(item['finished_at'])
        if name not in spans or interval[1] > spans[name][1]:
            spans[name] = interval
    return spans


def preferred_base(name, result):
    b = result['unit']['batch']
    if result['unit']['arm'] == 'bf16_full':
        return name
    if name.startswith(('head_', 'short_')):
        return name.rsplit('_', 1)[0] + '_base'
    if name.startswith('small_ext_repeat_'):
        return f'small_ext_repeat_paired_b{b}_base'
    if name.startswith('small_ext_'):
        return f'small_ext_b{b}_base'
    if name.startswith('s4_'):
        return '_'.join(name.split('_')[:2]) + '_base'
    if name.startswith('s3_'):
        return 'cap8192_b4_bf16_full_r1'
    if name.startswith('cap'):
        return f"cap{result['accuracy']['cap']}_b{b}_bf16_full_{name.split('_')[-1]}"
    if name.startswith('recheck_'):
        return 'recheck_' + preferred_base(name.removeprefix('recheck_'), result)
    return None


def base_control(name, result, runs, spans):
    candidates = [(tag, r) for tag, (r, _, _) in runs.items()
                  if r['unit']['arm'] == 'bf16_full' and r['configuration']['timing_only']
                  and geometry(r) == geometry(result)]
    if not candidates:
        raise ValueError(f'No resource-matched control for {name}')
    a, b = spans[name]
    preferred = preferred_base(name, result)
    def score(tag):
        c, d = spans[tag]
        overlap = max(0., min(b, d) - max(a, c))
        distance = max(0., a - d, c - b)
        return (tag == name, overlap > 0, tag == preferred, -distance, overlap)
    base_name, base = max(candidates, key=lambda v: score(v[0]))
    c, d = spans[base_name]
    overlap = max(0., min(b, d) - max(a, c))
    return base_name, base, overlap


def short_cap_results(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['run'].startswith('short_'):
            run = row['run'].rsplit('_', 1)[0]
            groups[run].append(row)
    results = []
    for run, group in sorted(groups.items()):
        expected = {('bf16_full', 4), ('w4_full', 4), ('w4_full', 6), ('w4_sparse', 4), ('w4_sparse', 6)}
        if {(row['setting'], row['k']) for row in group} != expected or len(group) != 5:
            raise ValueError(f'Incomplete short-cap comparison {run}')
        fastest = max(group, key=lambda row: row['all_slot_tokens_per_second'])
        scored = max(group, key=lambda row: row['scored_tokens_per_second'])
        results.append(dict(group=run, batch=scored['batch'], cap=scored['cap'],
                            all_slot_winner=fastest['run'], all_slot_ratio_to_base=fastest['all_slot_ratio_to_base'],
                            scored_winner=scored['run'], scored_ratio_to_base=scored['scored_ratio_to_base'],
                            scored_winner_truncations=scored['truncations'], scored_requests=scored['scored_requests']))
    return results


def make_report(root):
    runs = measured(root)
    spans = allocations(root)
    groups = defaultdict(list)
    for name, (result, _, _) in runs.items():
        groups[identity(result)].append(name)
    paired_audits = read(root / 'closeout_audits.json')
    verified = read(root / 'audit32_evidence_check.json')
    for key, audit in paired_audits.items():
        audit['evidence_check'] = verified[key]
        audit['source_id'] = key
        audit['held_result_sha256'] = sha((root / key / 'held_state/result.json').read_bytes())
        audit['draw_ledger_sha256'] = sha((root / key / 'draws.json').read_bytes())
    audit_ids = {identity(runs[v['source']][0]): key for key, v in paired_audits.items()}
    rows = []
    for name, (r, token_hash, result_hash) in sorted(runs.items()):
        cfg, unit = r['configuration'], r['unit']
        if not cfg['timing_only']:
            continue
        sparse = unit['arm'].endswith('_sparse')
        peers = sorted(tag for tag in groups[identity(r)] if tag != name)
        token = 'unmeasured'
        if peers:
            token = 'PASS' if all(runs[tag][1] == token_hash for tag in peers) else 'FAIL'
        if not sparse and token == 'unmeasured':
            raise ValueError(f'Unpaired dense source {name}')
        base_name, base, overlap = base_control(name, r, runs, spans)
        cpu = held = None
        if sparse:
            path = root / 'validation' / name / 'validation.json'
            v = read(path)
            counts = v['cpu_replay']
            if (counts['proposal'] != v['window'] * unit['batch'] * unit['k']
                    or any(counts[key] != v['window'] * unit['batch'] for key in ('correction_or_bonus','bonus','uniform_checks','acceptance_prefix'))):
                raise ValueError(f'Incomplete decision replay for {name}')
            cpu = dict(status='PASS', source_id='companion-' + name, start_round=v['start_round'],
                       window_batch_rounds=v['window'], validation_sha256=sha(path.read_bytes()), **counts)
            held = dict(source_id='companion-' + name, verify_steps=4, **v['held_state'])
        row = dict(run=name, model=cfg['model'].split('/')[-1], batch=unit['batch'], cap=r['accuracy']['cap'],
                   setting=unit['arm'], budget=cfg['budget'] if sparse else None, budget_policy=cfg.get('budget_policy'),
                   k=unit['k'], all_slot_tokens_per_second=r['output_tokens_per_second'],
                   scored_tokens_per_second=r['scored_output_tokens_per_second'], base_run=base_name,
                   base_allocation_overlap_seconds=round(overlap, 3), base_reference='overlapping' if overlap else 'separate',
                   all_slot_ratio_to_base=r['output_tokens_per_second']/base['output_tokens_per_second'],
                   scored_ratio_to_base=r['scored_output_tokens_per_second']/base['scored_output_tokens_per_second'],
                   E_R=r['E_R'], truncations=r['accuracy']['truncated'], correct=r['accuracy']['correct'],
                   scored_requests=r['completed_scored'], seconds=r['seconds'], all_tokens=r['output_tokens'],
                   scored_tokens=r['scored_output_tokens'], token_equality=dict(status=token, compared_to=peers),
                   CPU_decision_replay=cpu, held_state_audit=held, setting_32_step_audit=audit_ids.get(identity(r)),
                   source=dict(run_id=name, result_sha256=result_hash, records_sha256=r['records_sha256'],
                               normalized_tokens_sha256=token_hash, workload_fingerprint=cfg['workload_fingerprint']))
        row['ratios_to_contemporaneous_base'] = (
            dict(all_slot=row['all_slot_ratio_to_base'], scored=row['scored_ratio_to_base']) if overlap else None)
        rows.append(row)
    return dict(schema_version=1, scope='Completed P5 timing-mode cohorts, including timing reruns used for validation.',
        rate_definition='Both numerators use the same full engine wall time. All-slot includes filler tokens. E[R] is the mean number of appended tokens per request-round.',
        controls='Controls match model, workload, cap, batch, target bytes, KV capacity, GPU memory and resource charge. Overlap is for successful HQ allocations. Separate references are explicitly labeled.',
        validation='Token equality includes every scored and filler observation, token sequence and finish reason. CPU and held-state columns measure the named independent companion. Historical timing-only workers did not retain their own sampled distributions. Sparse native top-k has nonunique order and tie membership.',
        gate='5% held-out scored-throughput gate not demonstrated. Variable draft length and draft-type switching deferred.',
        fixed_settings='8B sparse 20% favors k6 at B4 cap 16384 and B8 caps 4096 and 8192. At B16 cap 4096 k4 leads scored throughput and k6 leads all-slot throughput. For 1.7B, sparse 5% k4 is near break-even at B8; B16 scored speedups were 1.059x and 1.031x.',
        audits=paired_audits, short_cap=short_cap_results(rows), rows=rows)


def markdown(report):
    lines=['# P5 fixed-setting measurements','',report['gate'],'', report['fixed_settings'],'',report['scope']+' '+report['rate_definition'],'',
           report['controls'],'',report['validation'],'',
           '## Newly admitted settings','',
           '| Diagnostic | VERIFY steps | Matched NORMAL rows | Single-token NORMAL rows | CPU proposals / outcomes |',
           '|---|---:|---:|---:|---:|']
    for name, audit in report['audits'].items():
        def cell(key):
            d=audit['comparisons'][key]
            return f"{d['bitwise_equal_rows']}/{d['rows']}"
        cpu=audit['CPU_replay']
        lines.append(f"| {name} | {audit['steps']} | {cell('normal_matched')} | {cell('normal_single')} | {cpu['proposal']} / {cpu['correction_or_bonus']} |")
    lines += ['', 'Each diagnostic sampled eight VERIFY steps in each source-context quartile. Exact-row counts compare warped FP32 target probabilities. JSON includes raw-logit equality and probability errors.','',
        '## Timing rows','',
        '| Model | B | Cap | Run | Setting | Budget | k | All tok/s | Scored tok/s | Base | All/base | Scored/base | E[R] | Capped | Correct / scored | Token equality | CPU replay | Held matched / single |',
        '|---|---:|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|']
    for r in report['rows']:
        v=r['held_state_audit']
        held='—' if not v else ' / '.join(f"{v[k]['exact']} of {v[k]['total']}" for k in ('normal_matched','normal_single'))
        cpu='—' if not r['CPU_decision_replay'] else 'PASS'
        er='—' if r['E_R'] is None else f"{r['E_R']:.3f}"
        budget='5% ↔ 20%' if r['budget_policy'] else '—' if r['budget'] is None else f"{r['budget']:.0%}"
        base=r['base_run']+(' (separate)' if r['base_reference']=='separate' else '')
        lines.append(f"| {r['model']} | {r['batch']} | {r['cap']} | {r['run']} | {r['setting']} | {budget} | {r['k']} | {r['all_slot_tokens_per_second']:.2f} | {r['scored_tokens_per_second']:.2f} | {base} | {r['all_slot_ratio_to_base']:.3f} | {r['scored_ratio_to_base']:.3f} | {er} | {r['truncations']} | {r['correct']}/{r['scored_requests']} | {r['token_equality']['status']} | {cpu} | {held} |")
    if report['short_cap']:
        lines += ['', '## Short output cap at high batch', '',
                  'The same 60 math observations ran with at most 1,024 output tokens. The cap tests short generation on this workload. Many problems ordinarily require longer answers.', '',
                  '| Group | All-slot winner | All/base | Scored winner | Scored/base | Scored-winner capped |',
                  '|---|---|---:|---|---:|---:|']
        for g in report['short_cap']:
            lines.append(f"| {g['group']} | {g['all_slot_winner']} | {g['all_slot_ratio_to_base']:.3f} | {g['scored_winner']} | {g['scored_ratio_to_base']:.3f} | {g['scored_winner_truncations']}/{g['scored_requests']} |")
    lines+=['','Run identifiers and content digests in the JSON identify sources independently of their storage location.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    result=make_report(root)
    for ext,content in [('json',json.dumps(result,indent=2,allow_nan=False)+'\n'),('md',markdown(result))]:
        target=root/('p5_report.'+ext)
        tmp=target.with_suffix('.'+ext+'.tmp')
        tmp.write_text(content)
        tmp.replace(target)


if __name__=='__main__':
    main()
