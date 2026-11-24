"""Strict seeded engine replay; this check is not a probability preservation gate."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import atomic_json
from qspec.w4_overlay import digest
from qspec.sparsespec_check import fingerprint


IGNORE_CONFIG={'timing_only','profile_components','measurement_mode','correctness','overlay_path','overlay_files','arm_seconds'}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def compare(reference,candidate):
    a=json.loads((reference/'result.json').read_text());b=json.loads((candidate/'result.json').read_text())
    def require(ok,message):
        if not ok:raise ValueError(message)
    plans=[]
    for root,result in ((reference,a),(candidate,b)):
        plan=json.loads((root.parent/'plan.json').read_text());plans.append(root.parent/'plan.json')
        require(fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})==plan['fingerprint'],'Corrupt source plan')
        require(result['fingerprint']==plan['fingerprint'] and result['configuration']==plan['config']
            and result['unit'] in plan['units'],'Result does not match its source plan')
    require(a['status']==b['status']=='measured','Both whole scored cohorts must be measured')
    require(not a['configuration'].get('timing_only',False),'Reference must retain original instrumentation')
    require(not a['configuration']['cuda_launch_blocking'] and not b['configuration']['cuda_launch_blocking'],
        'Launch-blocking diagnostics cannot validate production timing')
    config=lambda r:{k:v for k,v in r['configuration'].items() if k not in IGNORE_CONFIG}
    require(config(a)==config(b),'Semantic configuration differs')
    require(a['unit']==b['unit'],'Engine arm/batch/k/resources differ')
    for key in ('target_weight_content_fingerprint','target_weights_unchanged','kv_capacity','gpu_total_bytes',
                'charged_resources','role_graph_banks','output_tokens','scored_output_tokens','round_count',
                'completed_scored','completed_fillers','censored_fillers','accuracy'):
        require(a[key]==b[key],f'Result differs: {key}')
    require(a['target_weights_unchanged'] is True,'Target content audit did not pass')
    require(a['trace_rows']==a['output_tokens'],'Reference support coverage incomplete')
    require(a['integration_gate']['status']==b['integration_gate']['status']=='PASS','Integration check failed')
    if a['unit']['mode']=='pillar':
        require(a['q_sentinel']['status']=='PASS' and a['q_sentinel']['checked_request_rounds']==a['round_count'],
            'Reference actual-q sentinel incomplete')
    if b['configuration'].get('timing_only',False):
        require(b['trace_rows']==0 and b['q_sentinel']['status']=='disabled','Mixed timing-only evidence')
    else:
        require(b['trace_rows']==b['output_tokens'],'Candidate instrumented supports incomplete')
        if b['unit']['mode']=='pillar':
            require(b['q_sentinel']['status']=='PASS' and b['q_sentinel']['checked_request_rounds']==b['round_count'],
                'Candidate actual-q sentinel incomplete')
    aa=read_rows(reference/'records.jsonl');bb=read_rows(candidate/'records.jsonl')
    require(digest(reference/'records.jsonl')==a['records_sha256'],'Reference record fingerprint differs')
    require(digest(candidate/'records.jsonl')==b['records_sha256'],'Candidate record fingerprint differs')
    require(len(aa)==len(bb),'Observation count differs')
    ids=[r['entry']['observation_id'] for r in aa]
    require(len(set(ids))==len(ids),'Duplicate reference observation')
    for i,(x,y) in enumerate(zip(aa,bb)):
        # Includes completion order, slot, seed, prompt, scored/filler identity,
        # every output (including EOS and censored prefix), and finish reason.
        for key in ('entry','output_ids','finish_reason'):
            require(x[key]==y[key],f'Observation {i} {x["entry"]["observation_id"]} differs: {key}')
    ar=read_rows(reference/'rounds.jsonl');br=read_rows(candidate/'rounds.jsonl')
    require(ar==br,'Rejection/commit/rollback/retirement round ledger differs')
    require(len(ar)==a['round_count'],'Reference round ledger count differs')
    ai=read_rows(reference/'iterations.jsonl');bi=read_rows(candidate/'iterations.jsonl')
    fields=('phase','batch','contexts')
    require([{k:r[k] for k in fields} for r in ai]==[{k:r[k] for k in fields} for r in bi],
        'Phase schedule, refill alignment, context or number of forward calls differs')
    eligible=b['configuration'].get('timing_only',False) and not b['configuration'].get('profile_components',False)
    return dict(status='PASS',reference=str(reference.resolve()),candidate=str(candidate.resolve()),
        observations=len(aa),output_tokens=a['output_tokens'],rounds=len(ar),iterations=len(ai),
        timing_candidate_eligible_after_replay=eligible,
        input_sha256={str(root/name):digest(root/name) for root in (reference,candidate)
            for name in ('result.json','records.jsonl','rounds.jsonl','iterations.jsonl')}|{str(path):digest(path) for path in plans},
        scope='Strict seeded token/finish/lifecycle and verifier-decision replay only. Existing HF gate FAIL remains; this does not certify probability preservation or HF equivalence.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    try:result=compare(a.reference,a.candidate)
    except (ValueError,KeyError) as exc:
        atomic_json(a.out,dict(status='FAIL',error=str(exc)));raise
    atomic_json(a.out,result);print(json.dumps(result))


if __name__=='__main__':main()
