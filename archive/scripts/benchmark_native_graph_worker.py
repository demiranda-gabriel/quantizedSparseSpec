"""Allocated-A100 throughput worker; graph/async candidate is runtime-untested until run."""
from __future__ import annotations
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_build import assert_compute_node,assert_cuda_major,source_revisions
from qspec.sparsespec_check import MODEL,fingerprint
from qspec_archive.native_throughput import graph_counters


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--unit',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());cfg=plan['config']
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Changed plan')
    for name,h in plan['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=h:raise ValueError(f'Changed throughput source:{name}')
    if source_revisions(PROJECT/'code/third_party')!=cfg['source_revisions']:raise ValueError('Changed native revisions')
    if not __debug__:raise RuntimeError('Keep assertions enabled in this variant')
    unit=next(u for u in plan['units'] if u['name']==a.unit)
    import torch
    assert_cuda_major(torch.version.cuda,Path(os.environ['CUDA_HOME']))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,0):raise RuntimeError('Allocated A100 required')
    import flashinfer
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise RuntimeError('Custom FlashInfer required')
    import serve.run as native
    from serve.request.request import Request
    from serve.scheduler.scheduler import BaseScheduler
    from serve.sampling.sampler import Sampler
    if cfg['sampler_backend']=='warped':
        from qspec.spec import warp_probs
        def sample(self,logits,sampling_metadata,clip_length):
            if self.tp_ranks!=1:raise ValueError('TP1 adapter only')
            probs=warp_probs(logits[:clip_length],0. if sampling_metadata.is_greedy_sampling else sampling_metadata.temperature,cfg['top_k'],cfg['top_p'])
            if sampling_metadata.is_greedy_sampling:tokens=probs.argmax(-1)
            else:tokens=(probs/torch.empty_like(probs).exponential_()).argmax(-1)
            return tokens,probs
        Sampler.forward=sample
    original_seed=native.setup_seed;native.setup_seed=lambda _:original_seed(unit['seed'])
    phase=dict(measured=False,peak_active=0);original_admit=BaseScheduler.admit_requests
    def admit(self,*args,**kwargs):
        result=original_admit(self,*args,**kwargs)
        if phase['measured']:phase['peak_active']=max(phase['peak_active'],len(self.active_requests))
        return result
    BaseScheduler.admit_requests=admit
    runtime={};name='run_base_scheduler' if unit['mode']=='full' else 'run_spec_scheduler';original_run=getattr(native,name)
    def run(model,kv_pool,reqs,**kwargs):
        if sum(r.len_oracle_ctx for r in reqs)>=kv_pool.capacity*kv_pool.page_size:raise RuntimeError('Insufficient original-batch KV capacity')
        warm=[Request(item['prompt_token_ids'],cfg['warmup_tokens']) for item in unit['inputs']]
        original_run(model,kv_pool,warm,**kwargs);torch.cuda.synchronize();original_seed(unit['seed'])
        counters=graph_counters(model)
        torch.cuda.reset_peak_memory_stats();phase['measured']=True;start=time.perf_counter()
        result=original_run(model,kv_pool,reqs,**kwargs);torch.cuda.synchronize()
        runtime.update(engine_seconds=time.perf_counter()-start,peak_active=phase['peak_active'],peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            graph_token_counts={k:count-counters[k] for k,count in graph_counters(model).items()},
            captured_banks=model.captured_bsz.tolist() if model.captured_bsz is not None else [],
            graph_pool_memory_reserved_bytes=torch.cuda.memory_reserved())
        phase['measured']=False;return result
    setattr(native,name,run)
    requests=[Request(item['prompt_token_ids'],cfg['cap']) for item in unit['inputs']]
    started=time.perf_counter()
    outputs=native.run_inference(requests,model_name=MODEL,max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],
        cuda_graph=cfg['cuda_graph'],async_cpu=cfg['async_cpu'],kv_cache=unit['mode'],admit_policy='oracle',batch_policy='greedy',
        chunk_size=cfg['chunk_size'],clip_length=max(len(i['prompt_token_ids']) for i in unit['inputs'])+cfg['cap'],
        dtype='bfloat16',spec_stride=cfg['k'],budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],
        temperature=0. if unit['suite']=='greedy' else cfg['temperature'],result_dir=None)
    byid={x['id']:x for x in outputs}
    if set(byid)!=set(range(8)):raise RuntimeError('Missing native output IDs')
    records=[]
    for i,item in enumerate(unit['inputs']):
        raw=byid[i]['output_token_ids']
        if any(t<0 for t in raw):raise RuntimeError('Unresolved native dummy token')
        records.append(dict(problem_id=item['problem_id'],dataset=item['dataset'],raw_output_token_ids=raw,
            accounting_output_token_ids=raw[:cfg['cap']],total_tokens=min(len(raw),cfg['cap']),native_over_cap=len(raw)>cfg['cap']))
    runtime.update(total_inference_seconds=time.perf_counter()-started,torch=torch.__version__,flashinfer=flashinfer.__version__,
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    a.out.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out/'result.json',dict(fingerprint=plan['fingerprint'],unit=unit,configuration=cfg,records=records,**runtime,
        label=plan['label'],scope='No grades or per-round observer. Warmed boundary-only timer includes prefill/tails/sampler. Native returned IDs after its own dummy removal/EOS handling; canonical cap applied only in accounting. Strict correctness FAIL unchanged.'))
if __name__=='__main__':main()
