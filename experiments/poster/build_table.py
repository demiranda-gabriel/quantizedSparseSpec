"""Build the results table <grid>/grid.csv (one row per run) from finished runs. CPU only.

Usage, from the project directory:  python code/experiments/poster/build_table.py
The table the poster uses is committed as experiments/poster/data/grid.csv.

Columns
  ratio_*          tokens per second of the run / tokens per second of the base run of the same cohort
                   (model, batch, cap, repeat). "all" counts every output token, "scored" only the graded requests.
  tokens_per_round mean tokens a request commits per draft-verify round (E[R] on the poster).
  accept_rate      share of proposed draft tokens that were accepted.
  prefill_share    wall time spent loading new requests / measured seconds.
  t_base_step_ms   wall time of one decoding step of the base run of the same cohort.
  t_draft_step_ms  GPU time of one draft forward pass; t_verify_ms GPU time of the verification pass. Both come
                   from the instrumented profile run of the same workload, setting and draft length (three panel
                   workloads only), and only if that run passed its reference checks.
  t_other_ms       round time of THIS run - k * t_draft_step_ms - t_verify_ms.
  mean_context     mean request length (tokens) over decoding iterations.
  validation       base and 4-bit runs: the two repeats produced identical tokens (PASS/FAIL).
                   sparse runs: a CPU replay of 16 rounds of accept/reject decisions plus an audit of four
                   stored verification states (PASS/FAIL).
"""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                      # <project>/code/experiments/poster -> <project>
GRID = PROJECT / os.environ.get('QSPEC_GRID', 'results/poster_grid')   # run directories, job list, receipts
REL = GRID.relative_to(PROJECT)
sys.path.insert(0, str(PROJECT / 'code/scripts'))
from analyze_sparse_replay import replay
COLS = 'model,batch,cap,setting,k,repeat,tok_s_all,tok_s_scored,ratio_all,ratio_scored,tokens_per_round,accept_rate,prefill_share,t_base_step_ms,t_draft_step_ms,t_verify_ms,t_other_ms,mean_context,engine_commit,validation,run_dir'.split(',')
J = json.loads((GRID / 'jobs.json').read_text())


def read(p):
    return json.loads(Path(p).read_text())


def digest(records):
    h = hashlib.sha256()
    for line in records.read_text().splitlines():
        r = json.loads(line)
        h.update(json.dumps([r['entry'], r['output_ids'], r['finish_reason']], sort_keys=True, separators=(',', ':')).encode() + b'\n')
    return h.hexdigest()


def measure(job):
    run = GRID / job['name']
    if not (run / 'DONE').is_file():
        return None
    path = next(run.glob('b*_*/result.json'))
    r = read(path)
    plan = read(run / 'plan.json')
    if r['status'] != 'measured':
        return dict(status=r['status'], reason=r.get('reason'))
    if r['configuration'] != plan['config'] or r['fingerprint'] != plan['fingerprint'] or not r['target_weights_unchanged'] or r['integration_gate']['status'] != 'PASS':
        return dict(status='bad_evidence')
    ph = defaultdict(lambda: dict(n=0, wall=0., ctx=0., comp=defaultdict(float)))
    for line in (path.parent / 'iterations.jsonl').open():
        row = json.loads(line)
        p = ph[row['phase']]
        p['n'] += 1
        p['wall'] += row['wall_seconds']
        if row.get('contexts'):
            p['ctx'] += sum(row['contexts']) / len(row['contexts'])
        for c, m in row.get('components', {}).items():
            p['comp'][c] += m['cuda_stream_seconds']
    dec = 'verify' if 'verify' in ph else 'normal'
    out = dict(status='measured', tok_s=r['output_tokens_per_second'], scored=r['scored_output_tokens_per_second'], E_R=r.get('E_R'),
               acc=r.get('proposal_acceptance'), prefill_share=ph['prefill']['wall'] / r['seconds'],
               mean_context=ph[dec]['ctx'] / max(ph[dec]['n'], 1), k=r['unit']['k'], flashinfer=r.get('flashinfer'),
               fast=(r.get('fast_path_reference_checks') or {}).get('status'), qs=r['q_sentinel'].get('status'))
    if dec == 'normal':
        out['step_ms'] = 1000 * ph['normal']['wall'] / ph['normal']['n']
    else:
        n = ph['verify']['n']
        out['round_ms'] = 1000 * (ph['draft']['wall'] + ph['verify']['wall'] + ph['stall']['wall']) / n
        if job['profile']:
            out['draft_fwd'] = 1000 * ph['draft']['comp']['model_forward'] / ph['draft']['n']
            out['verify_fwd'] = 1000 * ph['verify']['comp']['model_forward'] / n
    if job['setting'] in ('base', 'q4') and not job['profile']:
        out['digest'] = digest(path.parent / 'records.jsonl')
    return out


def companion(name):
    v = GRID / 'validation' / name
    if not (v / 'TRACE_COMPLETE').exists():
        return None
    cache = v / 'validation.json'
    if cache.exists():
        return read(cache)
    try:
        counts = replay(v)
        cases = [read(f) for f in sorted((v / 'held_state/cases').glob('*/result.json'))]
        rows = [x for c in cases for x in c['rows'] if x['comparison'] == 'normal_matched']
        exact = sum(x['bitwise_equal'] for x in rows)
        ok = len(cases) == 4 and exact == len(rows) > 0
        val = dict(status='PASS' if ok else 'FAIL', cpu_replay=counts, held_matched=[exact, len(rows)], held_cases=len(cases))
    except Exception as exc:
        val = dict(status='FAIL', error=repr(exc))
    cache.write_text(json.dumps(val, indent=1) + '\n')
    return val


def main():
    cache_path = GRID / '.measure_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    m = {}
    for job in J['timing'] + J['profile']:
        n = job['name']
        if n in cache and cache[n].get('status') == 'measured':
            m[n] = cache[n]
            continue
        try:
            m[n] = measure(job)
        except Exception as exc:
            m[n] = dict(status='extract_error', reason=repr(exc))
        if m[n]:
            cache[n] = m[n]
    cache_path.write_text(json.dumps(cache) + '\n')
    model_tag = {'Qwen/Qwen3-8B': '8b', 'Qwen/Qwen3-1.7B': '1p7b'}
    prof = {}
    pchecks = {}
    for job in J['profile']:
        x = m.get(job['name'])
        if x and x['status'] == 'measured':
            ok = x['fast'] == 'PASS' and x['qs'] == 'PASS'
            pchecks[job['name']] = dict(fast_path=x['fast'], q_sentinel=x['qs'])
            if ok:
                prof[(job['model'], job['batch'], job['cap'], job['setting'], job['k'])] = x
        elif x:
            pchecks[job['name']] = x
    (GRID / 'profile_checks.json').write_text(json.dumps(pchecks, indent=1) + '\n')
    base = {}
    for job in J['timing']:
        x = m.get(job['name'])
        if job['setting'] == 'base' and x and x['status'] == 'measured':
            base[(job['model'], job['batch'], job['cap'], job['name'].split('_r')[1][0])] = x
    rows = []
    for job in J['timing']:
        x = m.get(job['name'])
        if not x:
            continue
        rep = job['name'].split('_c%d_r' % job['cap'])[1][0]
        row = dict(model=job['model'], batch=job['batch'], cap=job['cap'], setting=job['setting'], k=job['k'] or '', repeat=rep,
                   engine_commit=J['commit'], run_dir=str(REL / job['name']))
        if x['status'] != 'measured':
            row['validation'] = 'NOT MEASURED: %s %s' % (x['status'], x.get('reason') or '')
            rows.append(row)
            continue
        b = base.get((job['model'], job['batch'], job['cap'], rep))
        row.update(tok_s_all='%.2f' % x['tok_s'], tok_s_scored='%.2f' % x['scored'], prefill_share='%.4f' % x['prefill_share'],
                   mean_context='%.0f' % x['mean_context'])
        if b:
            row.update(ratio_all='%.4f' % (x['tok_s'] / b['tok_s']), ratio_scored='%.4f' % (x['scored'] / b['scored']), t_base_step_ms='%.3f' % b['step_ms'])
        if job['k']:
            row.update(tokens_per_round='%.4f' % x['E_R'], accept_rate='%.4f' % x['acc'])
            p = prof.get((job['model'], job['batch'], job['cap'], job['setting'], job['k']))
            if p:
                row.update(t_draft_step_ms='%.3f' % p['draft_fwd'], t_verify_ms='%.3f' % p['verify_fwd'],
                           t_other_ms='%.3f' % (x['round_ms'] - job['k'] * p['draft_fwd'] - p['verify_fwd']))
        if job['setting'] in ('base', 'q4'):
            other = job['name'].replace('_r%s_' % rep, '_r%s_' % ('2' if rep == '1' else '1'))
            y = m.get(other)
            if y and y.get('digest'):
                row['validation'] = 'repeat pair token-equal: ' + ('PASS' if y['digest'] == x['digest'] else 'FAIL')
            else:
                row['validation'] = 'repeat pair: pending'
        else:
            v = companion(job['name'])
            row['validation'] = 'companion: pending' if v is None else 'companion ' + v['status'] + (
                ': CPU replay %s; held state %d of %d matched rows equal' % (json.dumps(v.get('cpu_replay'), separators=(',', ':')), *v['held_matched']) if 'held_matched' in v else ' ' + v.get('error', ''))
        rows.append(row)
    tmp = GRID / 'grid.csv.tmp'
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in COLS})
    tmp.replace(GRID / 'grid.csv')
    print('rows', len(rows), 'measured', sum(1 for r in rows if r.get('tok_s_all')), 'profiles ok', len(prof))


if __name__ == '__main__':
    main()
