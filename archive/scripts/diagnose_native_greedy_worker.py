"""GPU-only short replay wrapping the UNMODIFIED D2 worker; captures valid target emissions."""
from __future__ import annotations
import argparse,json,sys,runpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_build import assert_compute_node
from qspec.sparsespec_check import fingerprint
from qspec_archive.greedy_diagnostic import query_rows,logit_info

class Captured(Exception):pass


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--unit',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());unit=next(u for u in plan['units'] if u['name']==a.unit)
    for name,h in plan['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=h:raise ValueError(f'Changed diagnostic source:{name}')
    original=json.loads(Path(plan['original_plan']).read_text());native_unit=unit['native_unit'];goals=unit['goals']
    native_plan=dict(config=original['config'],units=[native_unit]);native_plan['fingerprint']=fingerprint(native_plan)
    a.out.mkdir(parents=True,exist_ok=True);native_path=a.out/'native_plan.json';atomic_json(native_path,native_plan)
    import numpy as np
    import torch
    import serve.run as native
    import qspec.spec as policy
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler
    context=dict(active=False,rows=[]);records={};vectors={}
    original_warp=policy.warp_probs

    def capture(req,probe,token):
        pid=req.qspec_input['problem_id'];g=goals[pid]
        if pid in records:return
        vector=probe.pop('_vector');info=logit_info(vector,probe.pop('_dtype'),g['full_token'],g['sparse_token'])
        record=dict(**probe,**info,status='captured',emitted_token=int(token),problem_id=pid,
            original_prefix_matches=probe['conditioning_output']==g['prefix'],
            original_emission_matches=int(token)==g['expected_token'])
        record.pop('conditioning_output');record['conditioning_sha256']=fingerprint(probe['conditioning_output'])
        records[pid]=record;vectors[pid]=vector

    def wrap_prepare(cls):
        original_fn=cls.prepare_forward_inputs
        def prepare(self,*args,**kwargs):
            result=original_fn(self,*args,**kwargs)
            context['rows']=[]
            if context['active'] and result[0] is not None:
                for req in self.active_requests:req._diag_probe=None
                context['rows']=query_rows(result[0],self.active_requests)
            return result
        cls.prepare_forward_inputs=prepare
    wrap_prepare(BaseScheduler);wrap_prepare(SpecScheduler)

    def warp(logits,*args,**kwargs):
        if context['active']:
            for m in context['rows']:
                req=m['request'];pid=req.qspec_input['problem_id'];g=goals[pid]
                if req.status.name in ('NORMAL','VERIFY') and m['generated_index']==g['index']:
                    req._diag_probe=dict(generated_index=m['generated_index'],flat_row=m['flat_row'],
                        local_row=m['local_row'],phase=req.status.name,
                        conditioning_output=list(req.token_ids[req.len_input:req.len_input+g['index']]),
                        _dtype=str(logits.dtype),_vector=logits[m['flat_row']].detach().float().cpu().numpy().copy())
        probs=original_warp(logits,*args,**kwargs)
        if context['active'] and unit.get('force_full_reference',False):
            # Only full-mode calibration, before the probed position. Keep the
            # integer prefix identical while varying actual batch composition.
            for m in context['rows']:
                req=m['request'];g=goals[req.qspec_input['problem_id']];i=m['generated_index']
                if 0<=i<g['index']:
                    probs[m['flat_row']].zero_();probs[m['flat_row'],g['prefix'][i]]=1.
        return probs
    policy.warp_probs=warp
    original_verify=SpecScheduler.verify_outputs
    def verify(self,req,output_token_ids,**kwargs):
        probe=getattr(req,'_diag_probe',None)
        # Target rows beyond the first rejection condition on rejected tokens.
        # They are NEVER evidence about the emitted continuation.
        if context['active'] and probe and probe['local_row']<len(output_token_ids):
            capture(req,probe,output_token_ids[probe['local_row']])
        return original_verify(self,req,output_token_ids,**kwargs)
    SpecScheduler.verify_outputs=verify

    def wrap_update(cls,is_full):
        original_fn=cls.update_requests
        def update(self,*args,**kwargs):
            if context['active'] and is_full:
                ids=args[1] if len(args)>1 else kwargs['gen_token_ids_gpu']
                for req in self.active_requests:
                    probe=getattr(req,'_diag_probe',None)
                    if probe:capture(req,probe,int(ids[probe['flat_row']].item()))
            result=original_fn(self,*args,**kwargs)
            if context['active']:
                for req in result:
                    pid=req.qspec_input['problem_id']
                    if pid not in records:
                        records[pid]=dict(status='ended_before_probe',problem_id=pid,observed_output_tokens=len(req.token_ids)-req.len_input)
                if set(records)==set(goals):raise Captured()
            return result
        cls.update_requests=update
    wrap_update(BaseScheduler,True);wrap_update(SpecScheduler,False)
    # Old worker calls this once for unlabelled warmup requests and once for
    # real requests. No changes to its model/config/warmup/cap/sampler policies.
    name='run_base_scheduler' if native_unit['mode']=='full' else 'run_spec_scheduler';original_run=getattr(native,name)
    def run(model,kv_pool,reqs,**kwargs):
        context['active']=bool(reqs and hasattr(reqs[0],'qspec_input'))
        return original_run(model,kv_pool,reqs,**kwargs)
    setattr(native,name,run)
    worker=runpy.run_path(str(PROJECT/'code/scripts/sparsespec_check_worker.py'),run_name='diagnostic_wrapped_worker')
    sys.argv=['sparsespec_check_worker.py','--plan',str(native_path),'--unit',native_unit['name'],'--out',str(a.out/'native_completion')]
    try:worker['main']()
    except Captured:pass
    torch.cuda.synchronize()
    storage={};keys={}
    for i,(pid,v) in enumerate(sorted(vectors.items())):
        key=f'v{i}';storage[key]=v;keys[pid]=key
    temporary=a.out/'logits.tmp.npz';np.savez_compressed(temporary,**storage);temporary.replace(a.out/'logits.npz')
    atomic_json(a.out/'result.json',dict(fingerprint=plan['fingerprint'],unit=unit,records=records,vector_keys=keys,
        requested_goals=len(goals),captured_goals=len(records),complete=set(records)==set(goals),
        scope='Original-config short replay. Forced full-reference prefixes ONLY in labelled batch1 calibration. No correctness waiver.'))
if __name__=='__main__':main()
