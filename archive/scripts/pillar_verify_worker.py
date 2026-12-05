"""GPU held-prefix Pillar controls, isolated from every frozen producer."""
from __future__ import annotations
import argparse,array,json,sys
from collections import deque
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.w4_overlay import digest


def execute_groups(plan,out,model,pool,kwargs):
    import numpy as np
    import torch
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.base import FullCachePtr
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from serve.scheduler.spec_scheduler import SpecScheduler
    from qspec_archive.pillar_controls import allocation_order,suffix_for,geometry,audit_rows,audit_native_update
    from qspec.real_native_sampling import NativeRealSampler
    from qspec.real_sampling import RequestRNG
    from qspec.real_trace import ProbabilitySnapshot,save_trace
    from qspec.spec import warp_probs
    from types import SimpleNamespace
    cfg=plan['native_plan']['config'];warp={k:cfg['sampling'][k] for k in ('temperature','top_k','top_p')}
    if pool.kv_cache_class is not PillarCachePtr:raise ValueError('Control did not load the original Pillar backend')
    if any(m.__class__.__name__=='PackedDraftLinear' for m in model.target.model.modules()):raise ValueError('Packed control target')
    reports=[]
    for spec in plan['controls']:
        root=out/spec['key'];root.mkdir(exist_ok=True);finished=root/'result.json'
        if finished.exists():
            report=json.loads(finished.read_text())
            if report['fingerprint']!=plan['fingerprint']:raise ValueError('Changed saved Pillar group')
            for path,sha in report['artifacts'].items():
                if digest(root/path)!=sha:raise ValueError('Changed saved Pillar artifact')
            reports.append(report);continue
        torch.cuda.synchronize()
        if pool.num_free_pages!=pool.capacity:raise ValueError('Retained pages before Pillar control group')
        pool._free_gpu=set(range(pool.capacity));pool.phase_idx=spec['bootstrap']['initial_phase']
        allocated=[];log=[]
        scheduler=SpecScheduler(pool,model,**dict(kwargs,async_cpu=False))
        scheduler.is_request_complete=lambda *a,**kw:False
        def request(row,tokens=None):
            r=Request(row['prompt'] if tokens is None else tokens,512);r.attach_kv_pool(pool)
            r.control_id=row['observation_id'];allocated.append(r);return r
        def release():
            torch.cuda.synchronize()
            for r in allocated:
                if r.kv_cache_ptr is not None:r.retire()
            allocated.clear();scheduler.active_requests=[]
        def forward(group,chunk,stage):
            scheduler.active_requests=group;scheduler._args['chunk_size']=chunk
            meta,tensors=scheduler.prepare_forward_inputs();M=len(meta['token_ids']);phase=pool.phase
            if model._registered is not None:raise ValueError('Outstanding target registration')
            model._selected=None;model.set_request_roles([r.status for r in group])
            if model._selected is not model.target:raise ValueError('Control selected draft weights')
            model.register_input(**tensors)
            if model._registered is not model.target:raise ValueError('Control registered draft wrapper')
            banks=model.target.captured_bsz.tolist();eligible=[b for b in banks if b>=M and (b-M)/M<1]
            bank=min(eligible) if eligible else None
            logits=model(**tensors)
            log.append(dict(stage=stage,M=M,phase=phase,bank=bank,geometry=geometry(meta),
                requests=[dict(id=r.control_id,role=r.status.name,kv=r.len_kv_cache,
                    query=int(meta['token_indptr'][i+1]-meta['token_indptr'][i]),pages=list(r.kv_cache_ptr.indices)) for i,r in enumerate(group)]))
            return logits,meta
        def prefill(group,stage,until=None):
            active=[r for r in group if r.len_kv_cache<r.len_token_ids]
            while active:
                forward(active,32,stage);pool.step()
                if until is not None and until.len_kv_cache==until.len_token_ids:break
                active=[r for r in active if r.len_kv_cache<r.len_token_ids]
        try:
            initial=[request(r) for r in spec['bootstrap']['rows']]
            probe=next(r for r in initial if r.control_id==spec['probe'])
            prefill(initial,'source_bootstrap',probe)
            expected=spec['bootstrap']['expected_steps'];actual=list(log)
            if len(expected)!=len(actual):raise ValueError('Source bootstrap step count differs')
            for got,want in zip(actual,expected):
                if (got['M'],got['phase'],got['bank'])!=(want['total_query_rows'],want['metadata_phase'],want['graph_bank']):
                    raise ValueError('Source bootstrap shape/phase/bank differs')
                if [r['id'] for r in got['requests']]!=[r['id'] for r in want['group']]:raise ValueError('Source bootstrap order differs')
                for a,b in zip(got['requests'],want['group']):
                    if a['query']!=b['query_rows'] or a['kv']!=b['kv']+b['query_rows']:raise ValueError('Source bootstrap KV extent differs')
            torch.cuda.synchronize()
            for r in initial:
                if r is not probe:r.retire()
            group=[probe if row['observation_id']==spec['probe'] else request(row,row['prefix']) for row in spec['rows']]
            if list(probe.token_ids)!=spec['rows'][spec['probe_index']]['prefix']:raise ValueError('Unexpected held probe history')
            prefill(group,'companion_prefix')
            pages=[list(r.kv_cache_ptr.indices) for r in group];flat=[p for row in pages for p in row]
            if len(flat)!=len(set(flat)):raise ValueError('Aliased held prefix pages')
            page_tensor=torch.tensor(flat,device=pool.device,dtype=torch.long)
            held=pool._physical_mem_gpu.index_select(1,page_tensor).clone()
            held_bits=held.cpu().view(torch.uint16).numpy().copy()
            np.savez_compressed(root/'held_prefix.npz',kv=held_bits,pages=np.asarray(flat,np.int32))
            bootstrap_log=list(log);release()
            free=sorted(set(range(pool.capacity))-set(flat))
            if len(free)<72:raise MemoryError('Insufficient diagnostic suffix pages')
            tails=[free[i*9:(i+1)*9] for i in range(8)];tail_tensor=torch.tensor([p for row in tails for p in row],device=pool.device,dtype=torch.long)
            primary_geometry=None;primary_pages=None;variants=[]
            for variant in spec['variants']:
                pool._free_gpu=set(range(pool.capacity))-set(flat);pool.phase_idx=spec['phase']
                pool._physical_mem_gpu.index_copy_(1,page_tensor,held)
                pool._physical_mem_gpu.index_fill_(1,tail_tensor,7.5)
                if not torch.equal(pool._physical_mem_gpu.index_select(1,page_tensor),held):raise ValueError('Held KV restore differs')
                group=[]
                for i,row in enumerate(spec['rows']):
                    r=request(row,row['prefix']);r.kv_cache_ptr.indices=array.array('i',pages[i]);r.kv_cache_ptr.len_kv_cache=len(pages[i])
                    r.token_ids.extend(suffix_for(row,variant,spec['vocab_size']));r.initial_idx=0
                    r.real_rng=RequestRNG(1000+i);r.real_verify=None;r.real_targets={}
                    group.append(r)
                verify=variant!='normal9';queue=deque(allocation_order(tails,verify));original_alloc=pool.alloc_page
                def alloc():
                    if not queue:raise ValueError('Unexpected extra diagnostic page allocation')
                    page=queue.popleft()
                    if page not in pool._free_gpu:raise ValueError('Diagnostic suffix page is not free')
                    pool._free_gpu.remove(page);return page
                pool.alloc_page=alloc
                try:
                    if verify:
                        for r in group:
                            r.kv_cache_ptr,_=PillarCachePtr.from_kv_cache(r.kv_cache_ptr)
                            for _ in range(8):r.kv_cache_ptr.allocate_tokens(1)
                            r.status=Request.ReqExecType.VERIFY;r.len_draft_probs=8
                    logits,meta=forward(group,9,variant)
                    if queue:raise ValueError('Diagnostic suffix page allocation incomplete')
                finally:pool.alloc_page=original_alloc
                if len(meta['token_ids'])!=72 or log[-1]['bank']!=72 or log[-1]['phase']!=spec['phase']:
                    raise ValueError('Final source VERIFY query/bank/phase differs')
                if list(meta['request_type'])!=[2 if verify else 0]*8:raise ValueError('Wrong actual attention request types')
                physical=[list(r.kv_cache_ptr.indices) for r in group]
                if physical!=[a+b for a,b in zip(pages,tails)]:raise ValueError('Pair physical page mapping differs')
                current=geometry(meta)
                if primary_geometry is None:primary_geometry=current;primary_pages=physical
                elif variant!='verify9_future' and (current!=primary_geometry or physical!=primary_pages):
                    raise ValueError('Paired target input geometry differs')
                elif variant=='verify9_future':
                    if {k:v for k,v in current.items() if k!='token_ids'}!={k:v for k,v in primary_geometry.items() if k!='token_ids'}:
                        raise ValueError('Future suffix changed query geometry')
                    if any(current['token_ids'][9*i:9*i+4]!=primary_geometry['token_ids'][9*i:9*i+4] for i in range(8)):
                        raise ValueError('Future suffix changed common causal query prefix')
                probe_index=spec['probe_index'];row_index=9*probe_index+3
                raw_matrix=logits[:72].detach().clone();raw=raw_matrix[row_index].float()
                if verify:
                    engine=SimpleNamespace(batch=8,k=8,arm='bf16_sparse',warp=warp,model=model)
                    sampler=NativeRealSampler(engine);sampler.prepare(scheduler,meta,model.target)
                    ids,probs=sampler(logits,None,72)
                    snapshots=[r.real_verify for r in group]
                else:
                    probs=warp_probs(logits[:72],**warp);snap=ProbabilitySnapshot(probs)
                    snapshots=[(snap,9*i,9*(i+1)) for i in range(8)]
                meta.update(pool.output_snapshot(meta))
                identity,gathered=audit_rows(probs,meta['token_indptr'],FullCachePtr.copy_token_probs,snapshots)
                if verify:
                    for r in group:r.draft_probs[:8].fill_(1/probs.shape[1])
                    identity['native_update']=audit_native_update(scheduler,meta,ids,probs,gathered)
                direct=warp_probs(raw_matrix,**warp)[row_index]
                if not torch.equal(direct,probs[row_index]):raise ValueError('Direct raw-to-p extraction row differs')
                if not torch.equal(gathered[8*probe_index+3],direct):raise ValueError('Probe gathered row differs')
                P=len(spec['rows'][probe_index]['prompt'])
                probe_pages=torch.tensor(physical[probe_index][:P+4],device=pool.device,dtype=torch.long)
                shared=pool._physical_mem_gpu.index_select(1,probe_pages).contiguous().cpu().view(torch.uint16).numpy().copy()
                data=dict(raw=raw.cpu().numpy(),probability=direct.cpu().numpy(),gathered_probability=gathered[8*probe_index+3].cpu().numpy(),shared_prefix_kv=shared)
                if verify:
                    offset=int(meta['verify_kv_indptr'][probe_index]);length=group[probe_index].len_kv_cache
                    data['score_probe']=meta['dump_logits'][...,offset:offset+length].cpu().numpy().copy()
                np.savez_compressed(root/(variant+'.npz'),**data)
                save_trace(root/(variant+'_supports.npz'),snapshots[0][0].materialize())
                record=dict(variant=variant,execution=log[-1],snapshot_gather=identity,probe_global_row=row_index,
                    probe_gathered_row=8*probe_index+3,probe_output_index=4,held_prefix_restored_bitwise=True,
                    pointer_classes=[type(r.kv_cache_ptr).__name__ for r in group],target_wrapper_only=True,
                    physical_page_mapping_equal=True,query_heads=cfg['shape']['num_attention_heads'],kv_heads=cfg['shape']['num_key_value_heads'])
                variants.append(record);release()
            report=dict(status='DIAGNOSTIC_COMPLETE',fingerprint=plan['fingerprint'],control=spec,bootstrap=bootstrap_log,
                variants=variants,allocation_policy='Explicit paired physical page IDs; native prepare/attention untouched',
                artifacts={p.name:digest(p) for p in sorted(root.glob('*.npz'))},
                limits='Pillar backend and VERIFY forward are original. Known committed tokens teacher-force future suffix; no draft execution, original draft-written KV, acceptance or original asynchronous scheduler replay. No target-law certification.')
            atomic_json(finished,report);reports.append(report)
        finally:release()
        atomic_json(out/'progress.json',dict(completed=[r['control']['key'] for r in reports]))
    return reports


def compare_outputs(plan,out,reports):
    import numpy as np
    from qspec_archive.target_gap import distance
    from qspec_archive.prefix_controls import kv_difference
    comparisons=[];sources=[]
    for report in reports:
        spec=report['control'];root=out/spec['key']
        with np.load(root/'normal9.npz') as a:base={k:a[k] for k in a.files}
        with np.load(root/'verify9.npz') as a:verify={k:a[k] for k in a.files}
        for variant in spec['variants']:
            with np.load(root/(variant+'.npz')) as a:current={k:a[k] for k in a.files}
            comparisons.append(dict(group=spec['key'],variant=variant,versus_normal=distance(base['probability'],current['probability']),
                versus_verify=distance(verify['probability'],current['probability']),
                raw_vs_normal_max=float(np.abs(base['raw']-current['raw']).max()),
                shared_kv_vs_normal=kv_difference(base['shared_prefix_kv'],current['shared_prefix_kv'])))
            with np.load(plan['teacher_baselines'][spec['probe']]) as teacher:teacher_distance=distance(teacher['probability'],current['probability'])
            for source,records in plan['source_records'].items():
                record=next(r for r in records if r['entry']['observation_id']==spec['probe'])
                with np.load(record['target_support_file']) as a:
                    start,end=a['indptr'][4:6];original=np.zeros_like(current['probability']);original[a['indices'][start:end]]=a['probabilities'][start:end]
                sources.append(dict(group=spec['key'],variant=variant,source=source,versus_source=distance(original,current['probability']),versus_common_teacher=teacher_distance))
    return comparisons,sources


def run(plan,out):
    import torch
    import serve.run as native
    from serve.model.w4_draft import assert_target_unchanged
    cfg=plan['native_plan']['config'];state={}
    for name,sha in plan['native_plan']['source_hashes'].items():
        from qspec.sparsespec_check import fingerprint
        if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError('Changed original producer source:'+name)
    for name,sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path'])/name)!=sha:raise ValueError('Changed original overlay')
    for name,sha in cfg['marlin_proof_files'].items():
        if digest(name)!=sha:raise ValueError('Changed original resource proof')
    class Complete(Exception):pass
    @torch.inference_mode()
    def controlled(model,pool,reqs,**kwargs):
        state['reports']=execute_groups(plan,out,model,pool,kwargs)
        assert_target_unchanged(model.target.model,model.target_weight_snapshot,True)
        raise Complete()
    native.run_spec_scheduler=controlled
    unit=next(u for u in plan['native_plan']['units'] if u['arm']=='bf16_sparse')
    try:
        native.run_inference([],model_name=cfg['model'],max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=False,kv_cache='pillar',admit_policy='oracle',batch_policy='naive',chunk_size=32,
            clip_length=512,dtype='bfloat16',spec_stride=8,budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],
            temperature=.6,result_dir=None,draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode='bf16_control',draft_reserve_bytes=unit['reserve_bytes'])
    except Complete:pass
    else:raise RuntimeError('Pillar diagnostic boundary not reached')
    comparisons,sources=compare_outputs(plan,out,state['reports'])
    atomic_json(out/'result.json',dict(status='DIAGNOSTIC_COMPLETE',fingerprint=plan['fingerprint'],groups=len(state['reports']),
        comparisons=comparisons,source_comparisons=sources,target_weights_unchanged=True,scope=plan['scope']))


def main():
    from qspec.real_workload import fp
    from qspec.sparsespec_build import assert_compute_node,source_revisions
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text())
    if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt Pillar plan')
    for name,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/name)!=sha:raise ValueError('Changed Pillar diagnostic source:'+name)
    for name,sha in plan['input_hashes'].items():
        if digest(name)!=sha:raise ValueError('Changed Pillar diagnostic input:'+name)
    if source_revisions(PROJECT/'code/third_party')!=plan['source_revisions']:raise ValueError('Changed native revisions')
    import torch,flashinfer
    if not __debug__ or torch.cuda.get_device_capability()!=(8,0):raise ValueError('SM80/assertions required')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise ValueError('Wrong FlashInfer')
    run(plan,a.out);(a.out/'DONE').write_text('Pillar controls complete; no gate adopted.\n')


if __name__=='__main__':main()
