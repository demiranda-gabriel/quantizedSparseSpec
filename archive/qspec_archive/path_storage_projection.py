"""Source/cap-aware peak storage planning; no probability or correctness verdict."""
from __future__ import annotations
import json,math
from pathlib import Path
from qspec.generation import atomic_json
from qspec_archive.path_state import StorageLimit
from qspec_archive.path_conditioned_v2 import CoverageDiagnostic

GIB=1024**3
PROJECTION_POLICY=dict(first_cases=40,interval_cases=40,target_cases=400,safety_multiplier=1.15,
    filler_cohorts=2,additional_resume_snapshots=2,fixed_overhead_bytes=2*GIB,
    compression_credit=False,method='Uncompressed cap-bounded60-observation corpus plus filler/resume/overwrite allowances, full raw matrices and peak live scratch; max with empirical per-case extrapolation. Planning estimate, not a mathematical worst-case bound on arbitrary filler/attempt counts.')


def projection(plan,cases):
    policy=plan['projection'];cfg=plan['native_plan']['config'];unit=plan['source_result']['unit'];B=unit['batch'];Q=unit['k']+1
    workload=json.loads(Path(cfg['workload_path']).read_text());cap=cfg['diagnostic_cap'] or workload['sampling']['max_new_tokens'];tokenbytes=plan['KV_bytes_per_token'];V=cfg['shape']['vocab_size']
    corpus_tokens=sum(len(e['prompt_token_ids'])+cap+unit['k']+2 for e in workload['entries'])
    live_tokens=B*plan['state_capacity'];live=live_tokens*tokenbytes;target=max(policy['target_cases'],len(cases))
    # No compression credit: first40 cases are biased toward shorter prefixes.
    journal_model=corpus_tokens*tokenbytes+policy['filler_cohorts']*live+policy['additional_resume_snapshots']*live+target*B*Q*tokenbytes
    matched_extra=any('normal_matched' not in c['raw_aliases'] for c in cases)
    raw_model=((2+int(matched_extra))*target+2*len(plan['coverage']['special_observations']))*B*Q*V*2
    protected=2*len(plan['coverage']['special_observations'])*B*(Q//2)*tokenbytes
    raw_actual=journal_actual=other_actual=0
    for c in cases:
        raw_actual+=c['_projection_raw_bytes'];journal_actual+=c['_projection_journal_bytes'];other_actual+=c['_projection_other_bytes']
    n=len(cases);empirical_journal=math.ceil(journal_actual*target/n) if n else 0;empirical_raw=math.ceil(raw_actual*target/n) if n else 0
    persistent=max(journal_model,empirical_journal)+max(raw_model,empirical_raw)+protected+policy['fixed_overhead_bytes']
    peak=math.ceil(policy['safety_multiplier']*(persistent+live))
    return dict(checked_cases=n,cap_bytes=plan['storage_bytes'],projected_peak_bytes=peak,projected_persistent_before_margin_bytes=persistent,
        early_stop=peak>plan['storage_bytes'],components=dict(uncompressed_corpus=corpus_tokens*tokenbytes,journal_model=journal_model,raw_model=raw_model,
        filler_allowance=policy['filler_cohorts']*live,resume_allowance=policy['additional_resume_snapshots']*live,peak_live_scratch=live,
        protected_KV_arrays=protected,fixed_overhead=policy['fixed_overhead_bytes'],empirical_journal=empirical_journal,empirical_raw=empirical_raw),
        observed=dict(raw_bytes=raw_actual,journal_bytes=journal_actual,other_bytes=other_actual),policy=policy,
        scope='Storage planning only; no gate verdict. Source cap bounds per observation; filler/extra-resume counts remain explicit assumptions. Hard budget enforced independently.')


def annotated_cases(out,cases=None,*,start=0):
    out=Path(out)
    if cases is None:cases=[json.loads(p.read_text()) for p in sorted((out/'cases').glob('*/result.json'))]
    result=[]
    for i,c in enumerate(cases):
        if i<start:continue
        row=dict(c);folder=out/'cases'/f'case{i:05d}';raw=folder/'raw_bfloat16_bits.npz'
        row['_projection_raw_bytes']=raw.stat().st_size
        row['_projection_other_bytes']=sum((folder/n).stat().st_size for n in c['artifacts'] if n!=raw.name)+(folder/'result.json').stat().st_size
        journal=out/'kv_journal'/folder.name
        row['_projection_journal_bytes']=sum(p.stat().st_size for p in journal.rglob('*') if p.is_file()) if journal.exists() else 0
        result.append(row)
    return result


def check_projection(plan,out,cases=None,*,attempt=0,annotated=None):
    out=Path(out);rows=annotated_cases(out,cases) if annotated is None else annotated
    if len(rows)<plan['projection']['first_cases']:return None
    report=projection(plan,rows);report.update(fingerprint=plan['fingerprint'],attempt=attempt)
    atomic_json(out/'storage_projection.json',report)
    print('STORAGE_PROJECTION '+json.dumps(report),flush=True)
    if report['early_stop']:raise StorageLimit(f'Storage projection at{len(rows)}cases: peak{report["projected_peak_bytes"]}>{plan["storage_bytes"]}; diagnostic INCOMPLETE')
    return report


class ProjectedDiagnostic(CoverageDiagnostic):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.projection_block=-1;self.projection_rows=[]
    def persist(self):
        super().persist();n=len(self.cases);block=n//self.plan['projection']['interval_cases']
        if n>=self.plan['projection']['first_cases'] and block!=self.projection_block:
            self.projection_block=block
            self.projection_rows.extend(annotated_cases(self.out,self.cases,start=len(self.projection_rows)))
            check_projection(self.plan,self.out,attempt=self.attempt,annotated=self.projection_rows)
