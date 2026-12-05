"""GPU dense-BF16 teacher forcing at every emitted native prefix; per-observation resume."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec_archive.real_exactness import POLICY,compare_rows,summarize_observation,validate_trace
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node
from qspec.w4_overlay import digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--unit',required=True);p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--max-seconds',type=int,default=2700);p.add_argument('--out',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.chunk not in (16,32,64,128) or not 300<=a.max_seconds<=2800:p.error('chunk16/32/64/128 and max-seconds300..2800')
    run=a.run.resolve();unit=run/a.unit;result=json.loads((unit/'result.json').read_text());cfg=result['configuration']
    native_plan=json.loads((run/'plan.json').read_text())
    if fp({k:v for k,v in native_plan.items() if k!='fingerprint'})!=native_plan['fingerprint'] or result['fingerprint']!=native_plan['fingerprint'] or cfg!=native_plan['config']:
        raise ValueError('Native result/plan identity differs')
    if result['unit'] not in native_plan['units']:raise ValueError('Unknown native result unit')
    if result['status']!='measured' or result['unit']['name']!=a.unit:raise ValueError('Require a completed measured real arm')
    if digest(unit/'records.jsonl')!=result['records_sha256']:raise ValueError('Changed real output records')
    raw=(unit/'records.jsonl').read_text()
    if not raw.endswith('\n'):raise ValueError('Partial real output records')
    records=[json.loads(s) for s in raw.splitlines() if s]
    if len({r['entry']['observation_id'] for r in records})!=len(records):raise ValueError('Duplicate native observation')
    if sum(len(r['output_ids']) for r in records)!=result['output_tokens'] or result['trace_rows']!=result['output_tokens']:raise ValueError('Incomplete emitted-token ledger')
    for r in records:
        if digest(r['target_support_file'])!=r['target_support_sha256']:raise ValueError('Changed target support trace')
    cache=PROJECT/'hf_cache/hub'/('models--'+cfg['model'].replace('/','--'))
    if (cache/'refs/main').read_text().strip()!=cfg['model_revision']:raise ValueError('Dense reference revision differs')
    source_names=['scripts/check_aligned_real_exactness.py','qspec/real_exactness.py','qspec/spec.py']
    plan=dict(native_plan_fingerprint=result['fingerprint'],native_result_sha256=digest(unit/'result.json'),records_sha256=result['records_sha256'],
        model=cfg['model'],model_revision=cfg['model_revision'],policy=POLICY,chunk=a.chunk,sampling=cfg['sampling'],
        source_hashes={n:digest(PROJECT/'code'/n) for n in source_names},torch_environment='code/envs/hf',
        scope='Every emitted native token including EOS, completed fillers and censored filler prefixes; identical actual prefixes; probability bounds, no exact token-sequence requirement')
    plan['fingerprint']=fp(plan);out=(a.out or run/'exactness'/a.unit).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.exactness.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Changed teacher-forcing settings/sources; fresh output required')
    atomic_json(out/'plan.json',plan)
    if a.dry_run:print(json.dumps(dict(status='dry_run',observations=len(records),tokens=result['output_tokens'],fingerprint=plan['fingerprint'])));return
    assert_compute_node()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from qspec.spec import warp_probs
    started=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(str(cache/'snapshots'/cfg['model_revision']),local_files_only=True,
        dtype=torch.bfloat16,attn_implementation=POLICY['attention']).to('cuda').eval()
    summaries=[]
    for r in records:
        ident=r['entry']['observation_id'];path=out/(ident+'.json');tokens=r['output_ids']
        if path.exists():
            summary=json.loads(path.read_text())
            if summary['fingerprint']!=plan['fingerprint'] or summary['observation_id']!=ident or summary['checked_tokens']!=len(tokens):raise ValueError('Mixed teacher-forced checkpoint')
            summaries.append(summary);continue
        if time.monotonic()-started>a.max_seconds-90:
            atomic_json(out/'PAUSED.json',dict(next_observation=ident,completed=len(summaries),expected=len(records)));return
        with np.load(r['target_support_file']) as archive:trace={name:archive[name] for name in ('indptr','indices','probabilities')}
        validate_trace(trace,tokens,cfg['shape']['vocab_size']);metrics=[]
        with torch.inference_mode():
            inputs=torch.tensor([r['entry']['prompt_token_ids']],device='cuda',dtype=torch.long)
            outputs=model(input_ids=inputs,use_cache=True);past=outputs.past_key_values
            probabilities=warp_probs(outputs.logits[:,-1],**{n:cfg['sampling'][n] for n in ('temperature','top_k','top_p')})
            metrics.append(compare_rows(trace,0,probabilities,tokens[:1]));del outputs,probabilities
            for offset in range(0,len(tokens)-1,a.chunk):
                take=min(a.chunk,len(tokens)-1-offset)
                inputs=torch.tensor([tokens[offset:offset+take]],device='cuda',dtype=torch.long)
                outputs=model(input_ids=inputs,past_key_values=past,use_cache=True);past=outputs.past_key_values
                probabilities=warp_probs(outputs.logits[0],**{n:cfg['sampling'][n] for n in ('temperature','top_k','top_p')})
                metrics.append(compare_rows(trace,offset+1,probabilities,tokens[offset+1:offset+1+take]));del outputs,probabilities
            del past
        summary=summarize_observation(metrics,len(tokens));summary.update(observation_id=ident,fingerprint=plan['fingerprint'])
        atomic_json(path,summary);summaries.append(summary)
    checked=sum(s['checked_tokens'] for s in summaries)
    if len(summaries)!=len(records) or checked!=result['output_tokens']:raise ValueError('Teacher-forced coverage is incomplete')
    passed=all(s['status']=='PASS' for s in summaries)
    report=dict(status='PASS' if passed else 'FAIL',fingerprint=plan['fingerprint'],policy=POLICY,checked_tokens=checked,
        observations=len(summaries),failed_tokens=sum(s['failed_tokens'] for s in summaries),
        max_total_variation=max(s['max_total_variation'] for s in summaries),max_probability_error=max(s['max_probability_error'] for s in summaries),
        top1_disagreements=sum(s['top1_disagreements'] for s in summaries),near_tie_disagreements=sum(s['near_tie_disagreements'] for s in summaries),
        failing_observations=[s['observation_id'] for s in summaries if s['status']!='PASS'],seconds=time.monotonic()-started,scope=plan['scope'])
    atomic_json(out/'result.json',report);(out/'PAUSED.json').unlink(missing_ok=True)
    if passed:(out/'DONE').write_text('Every emitted target probability row within declared BF16 bounds; no tie exemptions.\n')
    print(json.dumps(report))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
