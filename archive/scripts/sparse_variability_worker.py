"""GPU-only approved variability controls. No producer files or operational policy change."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.w4_overlay import digest


def selection(plan,out):
    import numpy as np
    import torch
    from serve.attention.backend import BatchTopKWrapper
    from qspec_archive.selection_repeat import row_scores,evidence
    layers=plan['layers'];heads=plan['kv_heads'];lengths=plan['lengths'];n=len(lengths)
    starts=np.concatenate(([0],np.cumsum(lengths))).astype(np.int32)[:-1]
    index=torch.arange(sum(lengths),device='cuda',dtype=torch.int32)
    wrapper=BatchTopKWrapper(MAX_TOTAL_DRAFT_KV_LEN=plan['score_extent'],MAX_TOTAL_VERIFY_KV_LEN=plan['score_extent'],MAX_DRAFT_KV_LEN=plan['selected_extent'])
    score=torch.empty((layers,heads,plan['score_extent']),device='cuda',dtype=torch.float16)
    values=torch.empty((n,layers*heads,plan['selected_extent']),device='cuda',dtype=torch.float16)
    indices=torch.empty((n,layers*heads,plan['selected_extent']),device='cuda',dtype=torch.int32)
    i32=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    records=[];saved={}
    for case in plan['cases']:
        inputs=[row_scores(case,length) for length in lengths];ks=lengths[:] if case=='copy_all' else [min(length,118) for length in lengths]
        score.fill_(float('nan'))
        for start,data in zip(starts,inputs):score[...,int(start):int(start)+len(data)]=torch.tensor(data,device='cuda')
        score_bits=score[...,:sum(lengths)].view(torch.int16).cpu().numpy().copy();index_bits=index.cpu().numpy().copy()
        kwargs=dict(in_val=score,in_idx=index,in_val_start_pos=i32(starts),in_idx_start_pos=i32(starts),in_lens=i32(lengths),ks=i32(ks),num_requests=n,out_val=values,out_idx=indices)
        hashes=[];times=[];first=None
        for repeat in range(plan['repeats']):
            indices.fill_(-777);values.fill_(float('nan'))
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            begin.record();_,selected=wrapper.run(**kwargs);end.record()
            payload=selected[...,:max(ks)].cpu().numpy().copy()
            check=evidence(payload,inputs,starts,ks);hashes.append(check);times.append(begin.elapsed_time(end))
            if not bool((indices[...,max(ks):]==-777).all()):raise AssertionError('Topk wrote outside the inspected valid-prefix window')
            if first is None:first=check;saved[case+'_first']=payload
            elif check!=first and case+'_first_difference' not in saved:saved[case+'_first_difference']=payload
        if not np.array_equal(score[...,:sum(lengths)].view(torch.int16).cpu().numpy(),score_bits) or not np.array_equal(index.cpu().numpy(),index_bits):
            raise AssertionError('Selection modified immutable input')
        records.append(dict(case=case,repeats=len(hashes),ks=ks,ordered_variants=len({h['ordered_sha256'] for h in hashes}),
            set_variants=len({h['set_sha256'] for h in hashes}),all_membership_valid=True,inputs_unchanged=True,
            per_repeat=hashes,selection_cuda_ms=dict(mean=float(np.mean(times)),min=min(times),max=max(times))))
        atomic_json(out/'progress.json',dict(cases=records))
    np.savez_compressed(out/'representatives.npz',**saved)
    result=dict(status='DIAGNOSTIC_COMPLETE',fingerprint=plan['fingerprint'],cases=records,model_weights_loaded=False,
        scope='Fixed immutable native topk inputs; ordered winners versus sorted sets, valid membership/unique pages/tails. D2H per repetition waits for its result; no production fence experiment or sampler-law conclusion.')
    atomic_json(out/'result.json',result)


def teacher(plan,out):
    import array
    import numpy as np
    import torch
    import serve.run as native
    from serve.request.request import Request
    from serve.scheduler.scheduler import BaseScheduler
    from serve.model.w4_draft import assert_target_unchanged
    from qspec_archive.prefix_controls import input_suffix,kv_difference,PROBES
    from qspec.spec import warp_probs
    from qspec_archive.target_gap import distance
    from qspec.sparsespec_check import fingerprint
    cfg=plan['native_plan']['config'];state={};warp={k:cfg['sampling'][k] for k in ('temperature','top_k','top_p')}
    for name,sha in plan['native_plan']['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError('Changed original target source:'+name)
    for name,sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path'])/name)!=sha:raise ValueError('Changed teacher target overlay')
    for name,sha in cfg['marlin_proof_files'].items():
        if digest(name)!=sha:raise ValueError('Changed target resource proof')
    class ControlsComplete(Exception):pass

    @torch.inference_mode()
    def run(model,pool,reqs,**kwargs):
        state['model']=model
        if any(m.__class__.__name__=='PackedDraftLinear' for m in model.target.model.modules()):raise ValueError('Teacher target contains packed weights')
        for spec in plan['controls']:
            case=out/spec['key'];case.mkdir(exist_ok=True);report_path=case/'result.json';archive=case/'vectors.npz'
            if report_path.exists():
                old=json.loads(report_path.read_text())
                if old['fingerprint']!=plan['fingerprint'] or digest(archive)!=old['vectors_sha256']:raise ValueError('Changed saved teacher control')
                continue
            torch.cuda.synchronize()
            if pool.num_free_pages!=pool.capacity:raise ValueError('Fresh teacher case has retained KV pages')
            pool._free_gpu=set(range(pool.capacity));pool.phase_idx=0
            allocated=[];log=[];scheduler=BaseScheduler(pool,model,**dict(kwargs,async_cpu=False))
            scheduler.is_request_complete=lambda *a,**kw:False
            def request(row):
                r=Request(row['prompt'],1);r.attach_kv_pool(pool);r.control_id=row['observation_id'];allocated.append(r);return r
            def forward(group,chunk,stage,forced='auto'):
                scheduler.active_requests=group;scheduler._args['chunk_size']=chunk
                meta,tensors=scheduler.prepare_forward_inputs();M=len(meta['token_ids']);phase=pool.phase
                model._selected=None;model.set_request_roles([r.status for r in group]);model.register_input(**tensors)
                bank=None
                if forced=='auto':
                    banks=model.target.captured_bsz.tolist();allowed=[b for b in banks if b>=M and (b-M)/M<1]
                    bank=min(allowed) if allowed else None;logits=model(**tensors)
                else:
                    if model._registered is not model.target:raise ValueError('Stale or draft teacher registration')
                    executor=model._registered;model._registered=None
                    if forced=='eager':logits=executor.eager_runner(**tensors)
                    elif forced=='graph256':bank=256;logits=executor.graph_runners[256][phase](**tensors)
                    else:raise ValueError('Unknown diagnostic executor')
                log.append(dict(stage=stage,phase=phase,M=M,bank=bank,executor='graph' if bank else 'eager',
                    requests=[dict(id=r.control_id,kv=r.len_kv_cache,query=int(meta['token_indptr'][i+1]-meta['token_indptr'][i])) for i,r in enumerate(group)]))
                pool.step();return logits,meta
            def prefill(group,stage,*,until=None,forced='auto'):
                active=group[:]
                while active:
                    forward(active,32,stage,forced)
                    if until is not None and until.len_kv_cache==until.len_token_ids:break
                    active=[r for r in active if r.len_kv_cache<r.len_token_ids]
            try:
                if spec['bootstrap']:
                    boot=spec['bootstrap'];pool.phase_idx=boot['initial_phase'];initial=[request(r) for r in boot['rows']]
                    probe=next(r for r in initial if r.control_id==spec['probe']);prefill(initial,'scene_bootstrap',until=probe)
                    expected=boot['expected_steps'];actual=[x for x in log if x['stage']=='scene_bootstrap']
                    if len(actual)!=len(expected):raise ValueError('Original bootstrap step count not reproduced')
                    for got,wanted in zip(actual,expected):
                        if got['M']!=wanted['total_query_rows'] or got['bank']!=wanted['graph_bank'] or got['phase']!=wanted['metadata_phase']:
                            raise ValueError('Original bootstrap shape/bank/phase not reproduced')
                        if [r['id'] for r in got['requests']]!=[r['id'] for r in wanted['group']]:raise ValueError('Original bootstrap neighbour order differs')
                        for actual_row,source_row in zip(got['requests'],wanted['group']):
                            if actual_row['query']!=source_row['query_rows'] or actual_row['kv']!=source_row['kv']+source_row['query_rows']:
                                raise ValueError('Original bootstrap request query/KV extent differs')
                    torch.cuda.synchronize()
                    for r in initial:
                        if r is not probe:r.retire()
                    companions=[request(r) for r in spec['rows'][1:]];prefill(companions,'fixed_companions')
                    group=[probe]+companions
                else:
                    group=[request(r) for r in spec['rows']];prefill(group,'canonical_bootstrap',forced=spec['prefill_executor'])
                probe=group[0];P=len(spec['rows'][0]['prompt'])
                def probe_kv(count):
                    idx=torch.tensor(list(probe.kv_cache_ptr.indices[:count]),device=pool.device,dtype=torch.long)
                    return pool._physical_mem_gpu.index_select(1,idx).contiguous().cpu().view(torch.uint16).numpy().copy()
                prompt_kv=probe_kv(P)
                if spec['final_queries']==1:
                    for j in range(3):
                        for r,row in zip(group,spec['rows']):r.token_ids.append(row['continuation'][j])
                        forward(group,1,'incremental_prefix')
                pool.phase_idx=spec['final_phase']
                for r,row in zip(group,spec['rows']):
                    suffix,index=input_suffix(row,spec['final_queries']);r.token_ids.extend(suffix)
                logits,meta=forward(group,spec['final_queries'],'prediction')
                row_index=int(meta['token_indptr'][0])+index;raw=logits[row_index].detach().float()
                probability=warp_probs(raw,**warp)
                raw_cpu=raw.cpu().numpy().copy();prob_cpu=probability.cpu().numpy().copy();shared_kv=probe_kv(P+4)
                temporary=case/'vectors.tmp.npz';np.savez_compressed(temporary,raw=raw_cpu,probability=prob_cpu,prompt_kv=prompt_kv,shared_prefix_kv=shared_kv)
                temporary.replace(archive)
                atomic_json(report_path,dict(status='DIAGNOSTIC_ONLY',fingerprint=plan['fingerprint'],control=spec,
                    execution=log,vectors_sha256=digest(archive),kv_allocation_reset=True,
                    probe_prompt_pages=list(probe.kv_cache_ptr.indices[:P]),actual_final_query_rows=log[-1]['M'],
                    raw_dtype=str(logits.dtype),scope='Dense BF16 target-only full cache; fixed common row4 history; source sparse backend need not reproduce numerically'))
            finally:
                torch.cuda.synchronize()
                for r in allocated:
                    if r.kv_cache_ptr is not None:r.retire()
            atomic_json(out/'progress.json',dict(completed=[s['key'] for s in plan['controls'] if (out/s['key']/'result.json').exists()]))
        assert_target_unchanged(model.target.model,model.target_weight_snapshot,True)
        raise ControlsComplete()
    native.run_base_scheduler=run
    unit=next(u for u in plan['native_plan']['units'] if u['arm']=='bf16_full')
    try:
        native.run_inference([],model_name=cfg['model'],max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=False,kv_cache='full',admit_policy='oracle',batch_policy='naive',chunk_size=32,
            clip_length=512,dtype='bfloat16',spec_stride=unit['k'],budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],
            temperature=.6,result_dir=None,draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode='bf16_full',draft_reserve_bytes=unit['reserve_bytes'])
    except ControlsComplete:pass
    else:raise RuntimeError('Teacher driver did not finish through its diagnostic boundary')
    comparisons=[];sources=[]
    for probe in PROBES:
        with np.load(out/(probe+'_repeat0')/'vectors.npz') as archive:base={k:archive[k] for k in archive.files}
        for spec in (s for s in plan['controls'] if s['probe']==probe):
            with np.load(out/spec['key']/'vectors.npz') as archive:other={k:archive[k] for k in archive.files}
            comparisons.append(dict(key=spec['key'],variant=spec['variant'],raw_bitwise_equal=bool(np.array_equal(base['raw'],other['raw'])),
                raw_max_abs=float(np.abs(base['raw']-other['raw']).max()),raw_rms=float(np.sqrt(np.mean((base['raw'].astype(np.float64)-other['raw'])**2))),
                probability=distance(base['probability'],other['probability']),prompt_kv=kv_difference(base['prompt_kv'],other['prompt_kv']),
                shared_prefix_kv=kv_difference(base['shared_prefix_kv'],other['shared_prefix_kv'])))
        for run,records in plan['source_records'].items():
            source=next(r for r in records if r['entry']['observation_id']==probe)
            with np.load(source['target_support_file']) as archive:
                start,end=archive['indptr'][4:6];original=np.zeros_like(base['probability']);original[archive['indices'][start:end]]=archive['probabilities'][start:end]
            sources.append(dict(probe=probe,source=run,common_teacher_vs_source_p=distance(base['probability'],original)))
    atomic_json(out/'result.json',dict(status='DIAGNOSTIC_COMPLETE',fingerprint=plan['fingerprint'],comparisons=comparisons,
        source_comparisons=sources,target_weights_unchanged=True,scope=plan['scope'],
        limits='Full-cache teacher versus source Pillar target also changes attention backend. Original-scene controls combine original composition/order/phase; individual executor/token-neighbour/query/phase variants isolate their named factor. No preservation or speed PASS.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from qspec.sparsespec_build import assert_compute_node,source_revisions
    from qspec.real_workload import fp
    assert_compute_node();plan=json.loads(a.plan.read_text());a.out.mkdir(parents=True,exist_ok=True)
    if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt variability plan')
    for name,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/name)!=sha:raise ValueError('Changed variability source:'+name)
    for name,sha in plan['input_hashes'].items():
        if digest(name)!=sha:raise ValueError('Changed variability input:'+name)
    if source_revisions(PROJECT/'code/third_party')!=plan['source_revisions']:raise ValueError('Changed native revisions')
    import torch,flashinfer
    if not __debug__ or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Variability control requires SM80/assertions')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise ValueError('Wrong FlashInfer build')
    (selection if plan['probe']=='selection' else teacher)(plan,a.out)
    (a.out/'DONE').write_text('Diagnostic controls complete; no operational gate changed.\n')


if __name__=='__main__':main()
