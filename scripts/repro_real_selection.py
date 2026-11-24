"""GPU-only, model-free repro of short/unequal Pillar selection with partial retirement."""
from __future__ import annotations
import argparse
import array
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.w4_overlay import digest


def gpu(plan,out):
    import torch
    import flashinfer
    from serve.attention.backend import BatchTopKWrapper
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from qspec.real_selection import SafeSelectionDispatcher,SelectionBoundsError
    if not __debug__ or not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,0):raise RuntimeError('Repro requires SM80 and assertions')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise RuntimeError('Wrong FlashInfer source')
    for name,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/name)!=sha:raise ValueError('Changed repro source:'+name)
    if source_revisions(PROJECT/'code/third_party')!=plan['source_revisions']:raise ValueError('Changed native sources')
    cache=PillarCachePtr;cache.NUM_LAYERS=28;cache.NUM_KV_HEADS=8
    cache.MAX_TOTAL_VERIFY_KV_LEN=cache.MAX_TOTAL_DRAFT_KV_LEN=512*1024
    topk=BatchTopKWrapper(MAX_TOTAL_DRAFT_KV_LEN=512*1024,MAX_TOTAL_VERIFY_KV_LEN=512*1024,MAX_DRAFT_KV_LEN=6144)
    cases=[]
    def fixture(retired):
        contexts=plan['contexts'];R=[1,2,3,4,5,6,7,8];before=[p+9 for p in contexts]
        ptr=[0]
        for n in before:ptr.append(ptr[-1]+n)
        host=array.array('i',range(ptr[-1]));indices=torch.tensor(host,device='cuda:0',dtype=torch.int32)
        scores=torch.zeros((28,8,512*1024),device='cuda:0',dtype=torch.float16)
        pool=NS(device='cuda:0',capacity=ptr[-1]+1000);requests=[];metas=[];buffers=[]
        for i,prompt in enumerate(contexts):
            length=prompt+R[i];effective=prompt-1;k=min(128,length)-(R[i]+1)
            selected=torch.full((28,8,6144),-12345,device='cuda:0',dtype=torch.int32);buffers.append(selected)
            owner=NS(kv_pool=pool,indices=host[ptr[i]:ptr[i]+length],len_kv_cache=length,
                selected_indices_buffer_gpu=selected,selected_indices_ptr=selected.data_ptr())
            requests.append(NS(kv_cache_ptr=None if i in retired else owner,real_entry=dict(observation_id=f'repro-{i}')))
            scores[...,ptr[i]:ptr[i+1]]=torch.arange(before[i],device='cuda:0',dtype=torch.float16)
            if i not in retired:metas.append(dict(idx=i,prev_idx=i,num_selected_tokens=k,num_effective_kv_len=effective,
                ptr=selected.data_ptr(),len_kv_indices=length))
        previous=dict(request_type=[2]*8,verify_kv_indptr=ptr[:-1],all_kv_indptr=ptr,all_kv_len_arr=before,
            dump_logits=scores,dump_logits_len=ptr[-1],_real_all_kv_indices_host=host,_real_all_kv_indices_gpu_ptr=indices.data_ptr())
        args=dict(all_kv_indices_gpu=indices,all_kv_indptr_cpu=ptr)
        return requests,metas,previous,args,pool,buffers
    for name,retired in (('all_live',()),('one_retired',(3,)),('several_retired',(0,2,3,6)),('all_retired',tuple(range(8)))):
        requests,metas,previous,args,pool,buffers=fixture(retired);events=[]
        adapter=SafeSelectionDispatcher(cache,NS(active_requests=requests,kv_pool=pool),events.append)
        adapter.dispatch_update_selected_indices(wrappers=[None,topk],selected_indices_metadatas=metas,spec_cache_args=args,input_metadata=previous,device='cuda:0')
        torch.cuda.synchronize()
        for m in metas:
            i=m['idx'];k=m['num_selected_tokens'];n=m['num_effective_kv_len'];start=args['all_kv_indptr_cpu'][i]
            expected=args['all_kv_indices_gpu'][start+n-k:start+n].sort().values.expand(28,8,k)
            if not torch.equal(buffers[i][...,:k].sort().values,expected):raise AssertionError('Selected physical KV pages differ from exact topk reference')
            if not (buffers[i][...,k:]==-12345).all():raise AssertionError('Selected kernel wrote outside k')
        if any(not bool((buffers[i]==-12345).all()) for i in retired):raise AssertionError('Selection touched retired allocation')
        cases.append(dict(case=name,status='PASS',old_verify_count=8,live_verify_count=len(metas),exact_selected_pages=True,
            selected_tails_unchanged=True,retired_buffers_unchanged=True,events=events))
        atomic_json(out/'progress.json',dict(cases=cases));del adapter,requests,metas,previous,args,pool,buffers
    requests,metas,previous,args,pool,buffers=fixture(())
    for name in ('ks_exceeds_length','score_out_of_bounds','invalid_selected_pointer'):
        bad=[dict(m) for m in metas];snapshot=dict(previous)
        if name=='ks_exceeds_length':bad[0]['num_selected_tokens']=bad[0]['num_effective_kv_len']+1
        elif name=='invalid_selected_pointer':bad[0]['ptr']+=4
        else:snapshot['verify_kv_indptr']=[512*1024,*previous['verify_kv_indptr'][1:]]
        adapter=SafeSelectionDispatcher(cache,NS(active_requests=requests,kv_pool=pool))
        try:adapter.dispatch_update_selected_indices(wrappers=[None,topk],selected_indices_metadatas=bad,spec_cache_args=args,input_metadata=snapshot,device='cuda:0')
        except SelectionBoundsError as exc:cases.append(dict(case=name,status='PASS_REJECTED_BEFORE_LAUNCH',message=str(exc)))
        else:raise AssertionError('Invalid selection input did not fail closed')
        torch.cuda.synchronize()
    result=dict(status='PASS_DISPATCH_ONLY',fingerprint=plan['fingerprint'],cases=cases,model_weights_loaded=False,
        scope='Native topk/update kernels, real28-layer8-head metadata shape, short unequal contexts, partial retirement and negative host guards. Full real inference still requires rerun.')
    atomic_json(out/'result.json',result);(out/'DONE').write_text('Selection-only GPU checks PASS; full real inference remains separate.\n')
    print(json.dumps(dict(status=result['status'],cases=len(cases))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu-child',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=['scripts/repro_real_selection.py','qspec/real_selection.py','third_party/SparseSpec/serve/request/kv_cache_ptr/pillar.py',
        'third_party/SparseSpec/serve/attention/backend.py','third_party/SparseSpec/serve/attention/csrc/batch_topk.cuh']
    plan=dict(contexts=[35,45,52,73,100,170,220,249],layers=28,kv_heads=8,min_budget=128,budget_ratio=.05,
        score_extent=512*1024,selected_extent=6144,source_revisions=source_revisions(PROJECT/'code/third_party'),
        source_hashes={name:digest(PROJECT/'code'/name) for name in sources});plan['fingerprint']=fp(plan)
    path=out/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed selection repro plan; fresh output required')
    atomic_json(path,plan)
    if a.dry_run:print(json.dumps(dict(status='dry_run',fingerprint=plan['fingerprint'],model_weights_loaded=False)));return
    assert_compute_node()
    if a.gpu_child:gpu(plan,out);return
    env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
    env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',CUDA_LAUNCH_BLOCKING='1')
    subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(Path(__file__).resolve()),'--out',str(out),'--gpu-child'],
        env=env,cwd=PROJECT,check=True,timeout=600)


if __name__=='__main__':main()
