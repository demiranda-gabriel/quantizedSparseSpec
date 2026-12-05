"""Report matched P5 batch-four cohorts and export the instrumented round ledger."""
import json
import statistics
from pathlib import Path

from export_real_round_costs import export

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'results/P5_astra'
# Each entry gets a separate HQ allocation and immutable run directory.
RUNS=[(16384,1,arm,.20,True) for arm in ('bf16_full','w4_sparse','w4_full')]
RUNS += [(16384,1,arm,.20,False) for arm in ('w4_sparse','bf16_full')]
RUNS += [(8192,1,arm,.20,True) for arm in ('bf16_full','w4_sparse','w4_full')]
RUNS += [(16384,1,'bf16_sparse',.20,True),(16384,1,'w4_sparse',.05,True)]
RUNS += [(16384,2,arm,.20,True) for arm in ('bf16_full','w4_sparse','w4_full')]


def name(run):
    cap,repeat,arm,budget,timing=run
    policy=str(round(100*budget)) if arm.endswith('sparse') else ''
    return f'cap{cap}_b4_{arm}{policy}_r{repeat}'+('' if timing else '_instrumented')


def read(path):
    return json.loads(path.read_text())


def wall_phases(unit):
    phases={}
    with (unit/'iterations.jsonl').open() as stream:
        for line in stream:
            event=json.loads(line)
            phases.setdefault(event['phase'],[]).append(event['wall_seconds']*1000)
    return {k:statistics.mean(v) for k,v in phases.items()}


def main():
    from check_real_modes_parity import compare

    workload=read(ROOT/'workload/workload.json')
    rows=[];baseline={};identity=None
    for run in RUNS:
        cap,repeat,arm,budget,timing=run
        root=ROOT/name(run)
        plan=read(root/'plan.json');cfg=plan['config'];unit=root/('b4_'+arm)
        r=read(unit/'result.json')
        if not ((root/'DONE').is_file() and r['status']=='measured' and r['completed_scored']==30 and
                r['accuracy']['total']==30 and r['accuracy']['cap']==cap and r['configuration']==cfg and
                r['unit']==plan['units'][0] and r['unit']['arm']==arm and r['unit']['batch']==4 and r['unit']['k']==4 and
                cfg['timing_only']==timing and not cfg['profile_components'] and cfg['budget']==budget and
                cfg['workload_fingerprint']==workload['fingerprint'] and r['fingerprint']==plan['fingerprint'] and
                plan['overhead']==dict(stage_rows=True,parallel_cdf=True,fold_stall=True) and
                r['integration_gate']['status']=='PASS' and r['capacity_check']['sufficient'] and r['target_weights_unchanged']):
            raise ValueError(f'Incomplete or mismatched evidence in {root}')
        current=(plan['source_hashes'],cfg['model_revision'],cfg['mem_fraction'],r['kv_capacity'],r['charged_resources'],r['target_weight_content_fingerprint'])
        if identity is None:identity=current
        if identity!=current:raise ValueError(f'Unmatched source, target or pool in {root}')
        entry=dict(cap=cap,repeat=repeat,arm=arm,sparse_fraction=budget if arm.endswith('sparse') else None,
                   timing_only=timing,all_tps=r['output_tokens_per_second'],scored_tps=r['scored_output_tokens_per_second'],
                   E_R=r['E_R'],correct=r['accuracy']['correct'],truncated=r['accuracy']['truncated'],seconds=r['seconds'],
                   all_tokens=r['output_tokens'],scored_tokens=r['scored_output_tokens'],source=root.name)
        if not timing:
            entry['phase_wall_ms']=wall_phases(unit)
            if arm=='w4_sparse':
                if r['q_sentinel']['status']!='PASS' or r['q_sentinel']['checked_request_rounds']!=r['round_count']:
                    raise ValueError('Incomplete instrumented verification')
                entry['request_rounds_exported']=export(unit,ROOT/'instrumented_rounds.csv.gz')
        if arm=='bf16_full':baseline[cap,repeat,timing]=entry
        rows.append(entry)
    lines=['# Qwen3-8B long-context measurements','',
           'Batch 4, k=4, one original seed for each of the same 30 AIME/MATH problems. All-slot throughput includes fillers. Scored throughput uses the same elapsed time. Each ratio uses the base at the same cap, repeat and instrumentation setting.','',
           '| Cap | Run | Mode | Arm | All tok/s | All × | Scored tok/s | Scored × | E[R] | Correct / 30 | Truncated / 30 |',
           '|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        b=baseline[r['cap'],r['repeat'],r['timing_only']]
        r.update(all_ratio=r['all_tps']/b['all_tps'],scored_ratio=r['scored_tps']/b['scored_tps'])
        label=r['arm']+(f" {r['sparse_fraction']:.0%}" if r['sparse_fraction'] else '')
        mode='timing' if r['timing_only'] else 'instrumented'
        er='—' if r['E_R'] is None else f"{r['E_R']:.4f}"
        lines.append(f"| {r['cap']} | {r['repeat']} | {mode} | {label} | {r['all_tps']:.2f} | {r['all_ratio']:.4f} | {r['scored_tps']:.2f} | {r['scored_ratio']:.4f} | {er} | {r['correct']} | {r['truncated']} |")
    lines+=['','## Instrumented phase cost','']
    for r in rows:
        if not r['timing_only']:
            lines.append(r['arm']+' mean host wall time in milliseconds: '+', '.join(f'{k} {v:.3f}' for k,v in r['phase_wall_ms'].items())+'.')
    lines+=['','## Seeded replay','']
    for r in rows:
        if r['timing_only'] and r['cap']==16384 and (r['arm']=='bf16_full' or r['sparse_fraction']==.20 and r['arm']=='w4_sparse'):
            arm=r['arm']
            reference=ROOT/name((16384,1,arm,.20,False))/('b4_'+arm)
            try:
                replay=compare(reference,ROOT/r['source']/('b4_'+arm))
            except ValueError as exc:
                replay=dict(status='FAIL',error=str(exc))
            r['seeded_replay']=replay
            lines.append(f"{arm} repeat {r['repeat']} {replay['status']}. "+replay.get('error',''))
    lines.append('Only the two instrumented configurations have a cap-matched replay. Throughput is an engine measurement. The independent HF teacher check remains unresolved.')
    lines+=['','The file `instrumented_rounds.csv.gz` contains one row per request-round. Prefix length counts cached tokens immediately before the first DRAFT step. The four draft durations, VERIFY and bookkeeping are batch-level host wall intervals, shared across four rows. Folded bookkeeping includes waiting for VERIFY. Group by batch_round before summing elapsed time. The scored flag distinguishes filler rows.','',
            '## Cap comparison','']
    for arm in ('w4_full','w4_sparse'):
        pair=[next(r for r in rows if r['arm']==arm and r['timing_only'] and r['repeat']==1 and r['cap']==cap and r['sparse_fraction'] in (None,.20)) for cap in (8192,16384)]
        lines.append(f"{arm}, from cap 8192 to 16384, all-slot {pair[0]['all_ratio']:.3f}× to {pair[1]['all_ratio']:.3f}×; scored {pair[0]['scored_ratio']:.3f}× to {pair[1]['scored_ratio']:.3f}×.")
    for fn,body in [('long_context_report.json',json.dumps(dict(workload=workload['fingerprint'],rows=rows),indent=2)),('long_context_report.md','\n'.join(lines))]:
        p=ROOT/fn
        tmp=p.with_suffix('.tmp')
        tmp.write_text(body+'\n');tmp.replace(p)
    return rows


if __name__=='__main__':main()
