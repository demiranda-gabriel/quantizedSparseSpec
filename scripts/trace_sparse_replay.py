"""Capture a bounded native trajectory for first-difference diagnosis, outside throughput measurements."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
from qspec.generation import PROJECT, atomic_json
from qspec.w4_overlay import digest

class TraceDone(Exception):
    pass

def run_child(plan,unit,out,rounds,ordered,canonical):
    import numpy as np
    import torch
    from qspec.real_modes import ModeEngine
    from scripts import real_8b_worker
    original_run=ModeEngine.run

    def traced_run(engine):
        sampler=engine.sampler
        verify=sampler.verify
        draw=sampler._draw
        step=engine.step
        trace=[]
        draws={}
        selected={}
        past_scores={}
        def trace_draw(req,label,count):
            u=draw(req,label,count)
            draws.setdefault(req.real_entry['observation_id'],{}).setdefault(label,[]).extend(u.tolist())
            return u
        sampler._draw=trace_draw

        def trace_step(scheduler,prefill=False):
            active=scheduler.active_requests
            if active and active[0].status.name=='DRAFT' and active[0].cur_spec_idx==0:
                selected.clear()
                for slot,r in enumerate(active):
                    ptr=r.kv_cache_ptr
                    n=ptr.len_selected_indices_gpu
                    physical=np.array(ptr.indices,dtype=np.int32,copy=True)
                    ranks=np.argsort(physical)
                    raw=ptr.selected_indices_buffer_gpu[:,:,:n]
                    idx=raw.cpu().numpy()
                    loc=ranks[np.searchsorted(physical[ranks],idx)]
                    if not np.array_equal(physical[loc],idx):raise ValueError('Foreign selected page')
                    if canonical and n:
                        eligible=len(physical)-(ptr.len_loading_indices-n)
                        scores=past_scores[r.real_entry['observation_id']][...,:eligible]
                        if not np.isfinite(scores).all():raise ValueError('Nonfinite selection scores')
                        order=np.argsort(-scores.astype(np.float32),kind='stable',axis=-1)
                        loc=order[...,:n].copy()
                    if (ordered or canonical) and n:
                        # Diagnostic intervention only: preserve native membership and reorder by logical KV position.
                        loc.sort(axis=-1)
                        raw.copy_(torch.from_numpy(physical[loc]).to(raw.device))
                    selected[f'selected{slot}']=loc.astype(np.int32)
                    selected[f'prefix{slot}']=np.asarray(r.real_committed,dtype=np.int32)
            return step(scheduler,prefill)

        def support(x):
            vals,ids=x.topk(20,dim=-1)
            if not torch.equal((x!=0).sum(-1),(vals!=0).sum(-1)):raise ValueError('Support wider than 20')
            ids=ids.masked_fill(vals==0,x.shape[-1]);ids,order=ids.sort(-1)
            return ids.cpu().numpy().astype(np.int32),vals.gather(-1,order).cpu().numpy()

        def trace_verify(proposals,q,p,accept,correction,**kw):
            answer=verify(proposals,q,p,accept,correction,**kw)
            qi,qv=support(q);pi,pv=support(p)
            bi,bv=support(engine.last_probs.reshape(len(proposals),proposals.shape[1]+1,-1)[:,-1])
            data=dict(selected,bi=bi,bv=bv,qi=qi,qv=qv,pi=pi,pv=pv,proposals=proposals.cpu().numpy(),
                      accept=accept.cpu().numpy(),correction=correction.cpu().numpy(),
                      bonus=kw['bonus_tokens'].cpu().numpy(),reject=answer.first_reject.cpu().numpy(),outputs=answer.outputs.cpu().numpy())
            requests=sampler.scheduler.active_requests
            meta=engine.last_metadata
            for slot,r in enumerate(requests):
                start=meta['verify_kv_indptr'][slot];count=meta['all_kv_len_arr'][slot]
                data[f'scores{slot}']=meta['dump_logits'][...,start:start+count].cpu().numpy()
                past_scores[r.real_entry['observation_id']]=data[f'scores{slot}']
            index=len(trace)
            np.savez_compressed(out/f'round{index:03}.npz',**data)
            trace.append(dict(round=index,requests=[r.real_entry['observation_id'] for r in requests],
                              seeds=[r.real_entry['seed'] for r in requests],draws=dict(draws)))
            draws.clear()
            if len(trace)>=rounds:
                atomic_json(out/'draws.json',trace)
                raise TraceDone()
            return answer
        sampler.verify=trace_verify
        engine.step=trace_step
        return original_run(engine)
    ModeEngine.run=traced_run
    sys.argv=[str(real_8b_worker.__file__),'--plan',str(plan),'--unit',unit,'--out',str(out)]
    try:
        real_8b_worker.main()
    except TraceDone:
        if (out/'target_audit_after_failure.json').exists():raise ValueError('Target-byte check failed after deliberate stop')
        atomic_json(out/'trace_result.json',dict(rounds=rounds,producer_plan=str(plan),producer_digest=digest(plan),
                    diagnostic_digest=digest(__file__),ordered_selection=ordered,stable_ties=canonical,status='diagnostic_complete'))
        (out/'TRACE_COMPLETE').touch()
    else:raise ValueError('Cohort ended before requested probe')

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=48);p.add_argument('--ordered-selection',action='store_true');p.add_argument('--canonical-ties',action='store_true');p.add_argument('--child',action='store_true');a=p.parse_args()
    from qspec.sparsespec_build import assert_compute_node,build_environment
    assert_compute_node();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
    if (out/'TRACE_COMPLETE').exists():return
    plan=a.source.resolve()/'plan.json';data=json.loads(plan.read_text());cfg=data['config'];unit=data['units'][0]['name']
    if a.child:
        run_child(plan,unit,out,a.rounds,a.ordered_selection,a.canonical_ties);return
    env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
    env.update(PYTHONPATH=os.pathsep.join([cfg['overlay_path'],str(SOURCE),env['PYTHONPATH']]),LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',
        VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
    env.pop('VLLM_MARLIN_INPUT_DTYPE',None)
    with (out/'worker.log').open('a') as log:
        subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(Path(__file__).resolve()),
                        '--source',str(a.source.resolve()),'--out',str(out),'--rounds',str(a.rounds),'--child']+
                       (['--ordered-selection'] if a.ordered_selection else [])+(['--canonical-ties'] if a.canonical_ties else []),env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2600)

if __name__=='__main__': main()
