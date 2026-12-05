"""GPU child for raw target diagnostics; forced replay is never a throughput/gate result."""
from __future__ import annotations
import argparse,array,gc,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_build import assert_compute_node
from qspec.w4_overlay import digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--mode',choices=['native','hf'],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());out=a.out;out.mkdir(parents=True,exist_ok=True)
    for name,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/name)!=sha:raise ValueError('Changed raw diagnostic source:'+name)
    for name,sha in plan['input_hashes'].items():
        if digest(name)!=sha:raise ValueError('Changed raw diagnostic input')
    import numpy as np
    import torch
    from qspec.spec import warp_probs
    from qspec_archive.target_gap import generated_row
    cfg=plan['native_plan']['config'];warp={key:cfg['sampling'][key] for key in ('temperature','top_k','top_p')}
    records={r['entry']['observation_id']:r for r in plan['records']};goals={}
    for g in plan['goals']:goals.setdefault(g['observation_id'],{})[g['output_index']]=g
    vectors={};dtypes={};replay={}
    def save(g,variant,raw,prob):
        key=g['key']+'_'+variant
        if key+'_raw' in vectors:raise ValueError('Raw target row captured twice')
        dtypes[key]=str(raw.dtype);vectors[key+'_raw']=raw.detach().float().cpu().numpy().copy();vectors[key+'_p']=prob.detach().float().cpu().numpy().copy()

    if a.mode=='native':
        overlay=Path(cfg['overlay_path'])
        for name,sha in cfg['overlay_files'].items():
            if digest(overlay/name)!=sha:raise ValueError('Changed native overlay')
        for name,sha in plan['native_plan']['source_hashes'].items():
            from qspec.sparsespec_check import fingerprint
            if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError('Changed original replay producer:'+name)
        import serve.run as native
        from serve.request.request import Request
        from serve.model.w4_draft import load_manifest,MarlinBackend,assert_target_unchanged
        from qspec.real_native import RealNativeEngine
        from qspec.w4_preflight import integration_preflight
        from serve.scheduler.scheduler import BaseScheduler
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr
        manifest=load_manifest(cfg['draft_manifest'],cfg['shape'],(8,));MarlinBackend(manifest)
        PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN=cfg['draft_capacity'];PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN=cfg['verify_capacity']
        class ForcedSampler:
            def __init__(self,base):self.base=base
            def prepare(self,*args):self.base.prepare(*args)
            def __call__(self,logits,sampling_metadata,clip_length):
                ids,probs=self.base(logits,sampling_metadata,clip_length);s=self.base.scheduler;m=self.base.metadata
                for i,r in enumerate(s.active_requests):
                    point=generated_row(m['token_indptr'],i,r.len_token_ids,r.len_input,r.len_kv_cache==r.len_token_ids)
                    if point is None:continue
                    row,index=point;ident=r.real_entry['observation_id'];source=records[ident]
                    if index in goals.get(ident,{}):
                        g=goals[ident][index];save(g,'native_async',logits[row],probs[row])
                        with np.load(source['target_support_file']) as archive:
                            ptr=archive['indptr'];idx=archive['indices'][ptr[index]:ptr[index+1]];val=archive['probabilities'][ptr[index]:ptr[index+1]]
                        original=np.zeros(cfg['shape']['vocab_size'],np.float32);original[idx]=val
                        from qspec_archive.target_gap import distance
                        replay[g['key']]=distance(vectors[g['key']+'_native_async_p'],original)
                    if index<len(source['output_ids']):ids[row]=int(source['output_ids'][index])
                return ids,probs
        state={};unit=next(u for u in plan['native_plan']['units'] if u['arm']=='bf16_full')
        def run(model,kv_pool,reqs,**kwargs):
            state['model']=model
            integration_preflight(model,kv_pool,batch=8,k=unit['k'],vocab=cfg['shape']['vocab_size'],seed=20261124,cache_mode='full')
            workload=json.loads(Path(cfg['workload_path']).read_text());workload=dict(workload,sampling=dict(workload['sampling'],max_new_tokens=cfg['diagnostic_cap']))
            engine=RealNativeEngine(model,kv_pool,workload,'bf16_full',8,unit['k'],kwargs,600);engine.sampler=ForcedSampler(engine.sampler);engine.run()
            for r in engine.completed+engine.scheduler.active_requests:
                if r.real_committed!=records[r.real_entry['observation_id']]['output_ids']:raise ValueError('Forced source prefix replay did not reproduce full record')
            for r in engine.scheduler.active_requests:r.retire()
            torch.cuda.synchronize()
            if kv_pool.num_free_pages!=kv_pool.capacity:raise ValueError('Clean teacher requires all replay KV released')
            for g in plan['goals']:
                if not g['control']:continue
                source=records[g['observation_id']];prefix=source['entry']['prompt_token_ids']+source['output_ids'][:g['output_index']]
                request=Request(prefix,1);request.attach_kv_pool(kv_pool)
                scheduler=BaseScheduler(kv_pool,model,**dict(kwargs,async_cpu=False));scheduler.active_requests=[request]
                scheduler.is_request_complete=lambda *args,**kw:False
                while True:
                    remaining=request.len_token_ids-request.len_kv_cache
                    scheduler._args['chunk_size']=min(32,remaining-1) if remaining>1 else 1
                    metadata,tensors=scheduler.prepare_forward_inputs()
                    model._selected=None;model.set_request_roles([request.status]);model.register_input(**tensors);logits=model(**tensors)
                    if request.len_kv_cache==request.len_token_ids:
                        raw=logits[len(metadata['token_ids'])-1];save(g,'native_clean_b1',raw,warp_probs(raw,**warp))
                        torch.cuda.synchronize();request.retire();kv_pool.step();break
                    kv_pool.step()
            assert_target_unchanged(model.target.model,model.target_weight_snapshot,True)
            return engine.completed
        native.run_base_scheduler=run
        native.run_inference([],model_name=cfg['model'],max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],cuda_graph=True,async_cpu=True,
            kv_cache='full',admit_policy='oracle',batch_policy='naive',chunk_size=32,clip_length=16651,dtype='bfloat16',spec_stride=unit['k'],
            budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],temperature=.6,result_dir=None,
            draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode='bf16_full',draft_reserve_bytes=unit['reserve_bytes'])
        if len(replay)!=len(plan['goals']):raise ValueError('Incomplete native raw capture')
    else:
        from transformers import AutoModelForCausalLM
        cache=PROJECT/'hf_cache/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['model_revision']
        torch.backends.cuda.matmul.allow_tf32=False
        def evaluate(model,variant,chunk,controls_only):
            for ident,positions in goals.items():
                selected={index:g for index,g in positions.items() if not controls_only or g['control']}
                if not selected:continue
                source=records[ident];tokens=source['output_ids']
                with torch.inference_mode():
                    output=model(input_ids=torch.tensor([source['entry']['prompt_token_ids']],device='cuda',dtype=torch.long),use_cache=True);past=output.past_key_values
                    if 0 in selected:
                        raw=output.logits[:,-1];save(selected[0],variant,raw[0],warp_probs(raw,**warp)[0])
                    del output
                    for offset in range(0,len(tokens)-1,chunk):
                        take=min(chunk,len(tokens)-1-offset)
                        output=model(input_ids=torch.tensor([tokens[offset:offset+take]],device='cuda',dtype=torch.long),past_key_values=past,use_cache=True);past=output.past_key_values
                        matching=[i for i in selected if offset+1<=i<offset+1+take]
                        if matching:
                            raw=output.logits[0];probs=warp_probs(raw,**warp)
                            for index in matching:save(selected[index],variant,raw[index-offset-1],probs[index-offset-1])
                        del output
                    del past
        model=AutoModelForCausalLM.from_pretrained(str(cache),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        evaluate(model,'hf_bf16_sdpa_c64',64,False);evaluate(model,'hf_bf16_sdpa_c1',1,True)
        model.set_attn_implementation('eager');evaluate(model,'hf_bf16_eager_c64',64,True)
        del model;gc.collect();torch.cuda.empty_cache()
        model=AutoModelForCausalLM.from_pretrained(str(cache),local_files_only=True,dtype=torch.float32,attn_implementation='eager').to('cuda').eval()
        evaluate(model,'hf_fp32_eager_c64',64,True)
    np.savez_compressed(out/'logits.npz',**vectors)
    atomic_json(out/'result.json',dict(status='DIAGNOSTIC_ONLY',fingerprint=plan['fingerprint'],mode=a.mode,dtypes=dtypes,replay=replay,
        vector_count=len(vectors),scope=plan['scope'],hf_gate='FAIL retained; bounds unchanged'))


if __name__=='__main__':main()
