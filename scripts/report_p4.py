"""Rebuild the P4 tables from completed, matched real and synthetic cohorts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from summarize_astra_trials import RESULTS, phase_ms
from p4_timing_sources import load, real_source, grid_context_source

ROOT = RESULTS / 'P4_astra'
ARMS = ('bf16_full', 'bf16_sparse', 'w4_sparse', 'w4_full')
MODELS = {'1p7b': ('Qwen/Qwen3-1.7B', 8, (8,16,32,64), (1024,2048,4096,8192,16384,32768)),
          '8b': ('Qwen/Qwen3-8B', 4, (4,8,16), (1024,2048,4096,8192,16384))}


def read(path):
    return json.loads(path.read_text())


def check(condition, context):
    if not condition:
        raise ValueError(f'Incomplete or inconsistent evidence in {context}')


def plan_at(root, summary):
    plan = read(root/'plan.json')
    body = {key:value for key,value in plan.items() if key!='fingerprint'}
    check(hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()==plan['fingerprint'],root)
    if summary:
        check((root/'DONE').exists() and read(root/summary)['status']=='complete',root)
    return plan


def result_at(root, plan, name):
    r = read(root/name/'result.json')
    check(r['fingerprint']==plan['fingerprint'] and r['configuration']==plan['config']
          and r['unit'] in plan['units'] and r['unit']['name']==name,root/name)
    if r['status']=='measured':
        check(r['integration_gate']['status']=='PASS' and r['target_weights_unchanged'],root/name)
    return r


def table_row(values):
    def display(x):
        if x is None:
            return '—'
        return f'{x:.4f}' if isinstance(x,float) else str(x)
    return '| ' + ' | '.join(display(x) for x in values) + ' |'


def save(name, data, lines):
    for suffix, body in (('.json', json.dumps(data,indent=2,allow_nan=False)), ('.md','\n'.join(lines))):
        dest=ROOT/(name+suffix)
        temp=dest.with_suffix(suffix+'.tmp')
        temp.write_text(body+'\n')
        temp.replace(dest)


def real():
    workload = RESULTS/'P2/real_workload_1p7b/workload.json'
    workload_hash = hashlib.sha256(workload.read_bytes()).hexdigest()
    state=load()
    rows, audits = [], []
    lines = ['# Qwen3-1.7B on 60 real requests', '',
             'Each repeat uses the same 60 scored observations, temperature 0.6, k=8 and an answer cap of 16,384. All-slot throughput includes filler requests. Scored throughput uses the scored tokens over the same wall interval. Each speedup uses the BF16 full arm in its own batch and repeat.', '',
             '| Batch | Run | Arm | All tok/s | All × | Scored tok/s | Scored × | E[R] | Base ms | Draft ms | Verify ms | Bookkeeping ms | Correct / 60 | Truncated / 60 |',
             '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for batch in (8,16):
        identity=None
        for repeat in (1,2):
            cohort=f'real_b{batch}_r{repeat}'
            for arm in ARMS:
                name=f'b{batch}_{arm}'
                root=real_source(state,cohort,name)
                check(root is not None,cohort+'/'+name)
                plan=plan_at(root,None)
                c=plan['config']
                check(c['model']==MODELS['1p7b'][0] and c['k']==8 and c['sampling']['max_new_tokens']==16384
                      and c['timing_only'] and c['diagnostic_cap'] is None and not c['profile_components']
                      and not c['cuda_launch_blocking'] and arm in [u['arm'] for u in plan['units']]
                      and c['workload_sha256']==workload_hash and c['budget']==.05 and c['min_budget']==128
                      and plan['overhead']==dict(stage_rows=True, parallel_cdf=True, fold_stall=True),root)
                r=result_at(root,plan,name)
                check(r['status']=='measured' and r['capacity_check']['sufficient']
                      and r['completed_scored']==60 and r['accuracy']['total']==60 and r['accuracy']['cap']==16384
                      and r['trace_rows']==0 and r['q_sentinel']['status']=='disabled',root/name)
                expected=4*c['shape']['num_hidden_layers'] if arm.startswith('w4_') else 0
                check(r['q_sentinel']['packed_module_counts']==dict(target=0,draft=expected),root/name)
                if arm=='w4_full':
                    check(r['draft_attention']['draft_attention']=='full_kv_indices' and r['selection_checks']==0,root/name)
                current=[plan['source_hashes'],c['model_revision'],r['target_weight_content_fingerprint'],
                         r['gpu_total_bytes'],r['charged_resources'],r['kv_capacity']]
                if identity is None:
                    identity=current
                check(identity==current,root/name)
                all_rate,scored_rate=r['output_tokens_per_second'],r['scored_output_tokens_per_second']
                check(math.isclose(all_rate,r['output_tokens']/r['seconds']) and
                      math.isclose(scored_rate,r['scored_output_tokens']/r['seconds']),root/name)
                if arm=='bf16_full':
                    base_all,base_scored=all_rate,scored_rate
                phases=phase_ms(root/name)
                keys=('normal',) if arm=='bf16_full' else ('draft','verify','stall')
                check(all(phases[p]>0 for p in keys),root/name)
                row=dict(model=c['model'],batch=batch,repeat=repeat,arm=arm,all_tps=all_rate,all_ratio=all_rate/base_all,
                         scored_tps=scored_rate,scored_ratio=scored_rate/base_scored,E_R=r['E_R'],phase_ms=phases,
                         accuracy=r['accuracy'],source=str((root/name).relative_to(ROOT)),fingerprint=plan['fingerprint'])
                rows.append(row)
                lines.append(table_row([batch,repeat,arm,all_rate,row['all_ratio'],scored_rate,row['scored_ratio'],
                                        r['E_R'],*(phases.get(p) for p in ('normal','draft','verify','stall')),
                                        r['accuracy']['correct'],r['accuracy']['truncated']]))
    lines+=['','The base, draft, verify and bookkeeping columns give mean host wall time per iteration of each phase. The folded bookkeeping interval includes any wait for outstanding VERIFY work. E[R] counts committed tokens per speculative request-round. Prefill and refill contribute to both throughput measures.', '',
            '## Fixed-input sampler audit','',
            '| Arm | Batch | Logit rows | Accepted proposals | Corrections | Bonuses | Request-rounds |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('w4_sparse','w4_full'):
        root=ROOT/('oracle_'+arm.split('_')[1])
        plan=plan_at(root,None)
        for batch in (8,16):
            name=f'b{batch}_{arm}'
            r=result_at(root,plan,name)
            a=read(root/name/'audit.json')
            check(plan['config']['k']==8 and plan['config']['workload_sha256']==workload_hash
                  and a['status']=='PASS' and a['plan']==r['fingerprint'] and a['observations']==60
                  and a['corrections']+a['bonuses']==a['request_rounds']==r['round_count'],root/name)
            audits.append(dict(arm=arm,batch=batch,**a))
            lines.append(table_row([arm,batch,*(a[key] for key in ('logit_rows','accepted_proposals','corrections','bonuses','request_rounds'))]))
    lines+=['','Both samplers consumed identical live inputs with independent, identically seeded random streams at cap 64. These counts describe incremental sampler parity. Native emitted-path and target-law correctness retain the scope of their separate gates.', '',
            '## Repeat ranges','','| Batch | Arm | All-slot × range | Scored × range |','|---:|---|---:|---:|']
    for batch in (8,16):
        for arm in ARMS[1:]:
            group=[x for x in rows if x['arm']==arm and x['batch']==batch]
            spans=[f"{min(x[k] for x in group):.3f}–{max(x[k] for x in group):.3f}" for k in ('all_ratio','scored_ratio')]
            lines.append(table_row([batch,arm,*spans]))
    lines+=['','## Worker-loss exclusions','',
            'The worker loss at 01:07:39 UTC on November 26 interrupted the real runs. The table retains eight arms completed before that loss and uses fresh runs after the original controllers drained for the other eight. Each JSON row records its source directory.','',
            '| Batch | Repeat | Arms retained before the loss | Arms measured after recovery |','|---:|---:|---|---|']
    for b in (8,16):
        for rep in (1,2):
            group=[r for r in rows if r['batch']==b and r['repeat']==rep]
            lines.append(table_row([b,rep,*[', '.join(r['arm'] for r in group if (r['source'] in state['legacy'])==old) or '—' for old in (True,False)]]))
    save('real_1p7b_report',dict(workload_sha256=workload_hash,rows=rows,oracles=audits),lines)


def grid():
    state=load()
    rows=[]
    lines=['# SparseSpec synthetic step speedups','',
           'Each speedup divides the mean CUDA-event time for a BF16 full target forward by the mean draft forward time in the same model, batch and initial context. Synthetic prompts share seeds and the full active batch stays resident. Each window follows 16 warmup output slots and ends when the fastest request adds at least 64 slots. These ratios describe model forwards only.', '',
           '| Model | Batch | Context | Base ms | BF16 sparse × | W4 sparse × | W4 full × | Capacity status |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    measured=0
    for tag,(model,k,batches,contexts) in MODELS.items():
        for batch in batches:
            cohort=f'grid_{tag}_b{batch}'
            for context in contexts:
                root,missing_reason=grid_context_source(state,cohort,batch,context,ARMS)
                check(root is not None,(cohort,context))
                plan=plan_at(root,None)
                c=plan['config']
                check(c['model']==model and c['batch']==batch and c['k']==k and c['warmup_tokens']==16
                      and c['decode_tokens']==64 and c['mem_fraction']==(.94 if batch==64 else .98),root)
                results=[]
                for arm in ARMS:
                    name=f'b{batch}_L{context}_{arm}'
                    if (root/name/'result.json').exists():
                        results.append(result_at(root,plan,name))
                    else:
                        check(missing_reason,root/name)
                        results.append(None)
                base=results[0]
                p=base['preflight'] if base else None
                check(all(r is None or (r['preflight']==p and r['unit']['context']==context) for r in results),root)
                base_ms=None
                ratios=[]
                statuses=[]
                for arm,r in zip(ARMS,results):
                    phase='target' if arm=='bf16_full' else 'draft'
                    ms=ratio=None
                    events=0
                    status=r['status'] if r else 'unmeasured_after_retry'
                    if status=='measured':
                        check(base['status']=='measured' and r['target_weight_content_fingerprint']==base['target_weight_content_fingerprint']
                              and r['charged_resources']==base['charged_resources'] and r['packed_modules']==dict(target=0,
                                draft=4*c['shape']['num_hidden_layers'] if arm.startswith('w4_') else 0),root)
                        times=[x['model_device_ms'] for x in r['iteration_records']
                               if x['phase']==phase and x['model_device_ms'] is not None]
                        events=len(times)
                        ms=r['phases'][phase]['model_device_ms']['mean']
                        check(events and ms>0 and math.isclose(mean(times),ms),root)
                        if arm=='bf16_full':
                            base_ms=ms
                        ratio=base_ms/ms
                    elif status=='skipped_pool_capacity':
                        check(p['required_tokens']>=p['estimated_native_capacity'],root)
                    elif status=='skipped_index_capacity':
                        check(p['required_tokens']>=min(c['draft_capacity'],c['verify_capacity']),root)
                    elif status=='unmeasured_after_retry':
                        check(missing_reason,root)
                    else:
                        raise ValueError(f'Unresolved unit {root}/{r["unit"]["name"]}')
                    statuses.append(status)
                    ratios.append(ratio)
                    rows.append(dict(model=model,batch=batch,context=context,k=k,arm=arm,status=status,
                                     base_ms=base_ms,draft_ms=ms if arm!='bf16_full' else None,ratio=ratio,
                                     events=events,capacity=p,reason=missing_reason if r is None else None,source=str(root.relative_to(ROOT)),plan=plan['fingerprint']))
                measured+=all(s=='measured' for s in statuses)
                reason='retry stopped (see below)' if 'unmeasured_after_retry' in statuses else 'measured' if all(s=='measured' for s in statuses) else (
                    f"{', '.join(dict.fromkeys(statuses))}, {p['required_tokens']} slots required, pool {p['estimated_native_capacity']}")
                lines.append(table_row([model,batch,context,base_ms,*ratios[1:],reason]))
    lines.insert(2,f'All four arms ran at {measured} of 39 requested geometries. The table gives the resource check for the remaining geometries.\n')
    lines+=['','The KV pool charges identical target weights, packed draft weights and reserve bytes to all four arms within a batch, including the BF16 controls. Each measured unit passed its local role, graph and cache checks. The standalone packed-weight and native-kernel gates retain their original tolerances. The accompanying JSON includes individual event counts, preflight capacity in tokens and per-arm device means.']
    lines+=['','The initial batch-8 grid attempt overlapped the worker-loss interval. All grid timings in this report come from fresh runs after the original controllers drained.']
    lines+=['','At 1.7B batch 64 the BF16 sparse preflight requested 334 MiB with 249 MiB free at context 1024. The single retry used memory fraction 0.94 for all four arms, leaving more space for the unchanged preflight while reducing KV capacity. All other batches used 0.98. The table and JSON use the matched retry plan for batch 64.']
    misses={r['reason'] for r in rows if r['reason']}
    lines.extend(sorted(misses))
    save('step_grid_report',dict(cells=39,fully_measured_cells=measured,rows=rows),lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('real','grid'))
    args=parser.parse_args()
    (real if args.task=='real' else grid)()
