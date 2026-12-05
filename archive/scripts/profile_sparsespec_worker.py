"""GPU-only native phase profiler, separate from the resumable D2 correctness worker."""
from __future__ import annotations
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import atomic_json,PROJECT
from qspec.native_phases import PhaseRecorder,admit_oracle_batch
from qspec.sparsespec_check import MODEL,fingerprint,round_accounting,validate_gate
from qspec.sparsespec_build import assert_compute_node,assert_cuda_major,source_revisions


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--unit',required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());cfg=plan['config']
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Changed plan')
    for name,expected in cfg['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=expected:raise ValueError(f'Changed profile source: {name}')
    if source_revisions(PROJECT/'code/third_party')!=cfg['sources']:raise ValueError('Changed native sources')
    validate_gate(Path(cfg['d1']));unit=next(u for u in plan['units'] if u['name']==a.unit)
    import torch
    assert_cuda_major(torch.version.cuda,Path(os.environ['CUDA_HOME']))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,0):raise RuntimeError('Allocated A100 required')
    import flashinfer
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise RuntimeError('Custom FlashInfer required')
    import serve.run as native
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler
    from serve.model.graph_model import CUDAGraphModelWrapper
    from serve.attention.backend import BatchTopKAttention,BatchTopKWrapper
    from serve.sampling.sampler import Sampler
    from serve.sampling.rejection_sampler import RejectionSampler
    from serve.request.request import Request
    from qspec.spec import warp_probs
    recorder=PhaseRecorder(torch.cuda)
    original_seed=native.setup_seed;native.setup_seed=lambda _:original_seed(unit['seed'])
    original_admit=BaseScheduler.admit_requests
    def admit(self,pending):
        return admit_oracle_batch(self,pending,original_admit)
    BaseScheduler.admit_requests=admit

    def sample(self,logits,sampling_metadata,clip_length):
        if self.tp_ranks!=1:raise ValueError('TP1 profile only')
        def call():
            p=warp_probs(logits[:clip_length],sampling_metadata.temperature,cfg['top_k'],cfg['top_p'])
            return (p/torch.empty_like(p).exponential_()).argmax(-1),p
        return recorder.wall('sampling',call)
    Sampler.forward=sample

    def wrap_wall(cls,name,label):
        original=getattr(cls,name)
        def call(self,*args,**kwargs):return recorder.wall(label,lambda:original(self,*args,**kwargs))
        setattr(cls,name,call)
    def wrap_device(cls,name,label):
        original=getattr(cls,name)
        def call(self,*args,**kwargs):return recorder.device(label,lambda:original(self,*args,**kwargs))
        setattr(cls,name,call)
    wrap_wall(CUDAGraphModelWrapper,'forward','model')
    wrap_wall(CUDAGraphModelWrapper,'register_input','register_input')
    wrap_device(BatchTopKAttention,'rematerialize_scores','score')
    wrap_device(BatchTopKWrapper,'run','select')
    wrap_device(RejectionSampler,'forward','rejection')

    def wrap_prepare(cls):
        original=cls.prepare_forward_inputs
        def prepare(self,*args,**kwargs):
            if recorder.enabled:
                # Snapshot before prepare allocates pending KV; classify original request states.
                active=list(self.active_requests);statuses={r.status.name for r in active}
                if active and all(not r.prefilled for r in active):phase='prefill'
                elif unit['mode']=='full' and statuses=={'NORMAL'}:phase='target'
                elif statuses=={'DRAFT'}:phase='draft'
                elif statuses=={'VERIFY'}:phase='verify'
                else:phase='mixed'
                contexts=[len(r.token_ids)-r.len_draft_probs for r in active]
                recorder.start(dict(phase=phase,batch=len(active),context_min=min(contexts,default=0),
                    context_max=max(contexts,default=0),rounds=[],completed=0))
            return recorder.wall('prepare',lambda:original(self,*args,**kwargs))
        cls.prepare_forward_inputs=prepare
    wrap_prepare(BaseScheduler);wrap_prepare(SpecScheduler)

    def wrap_update(cls):
        original=cls.update_requests
        def update(self,*args,**kwargs):
            result=recorder.wall('update',lambda:original(self,*args,**kwargs))
            if recorder.enabled and recorder.current is not None:recorder.current['completed']=len(result)
            return result
        cls.update_requests=update
    wrap_update(BaseScheduler);wrap_update(SpecScheduler)
    original_verify=SpecScheduler.verify_outputs
    def verify(self,request,output_token_ids,**kwargs):
        if recorder.enabled and recorder.current is not None:
            row=round_accounting(proposed=request.len_draft_probs,output=output_token_ids,
                prefix_length=len(request.token_ids)-request.len_draft_probs,prompt_length=request.len_input,
                cap=cfg['cap'],eos_ids=cfg['eos_ids'],after_terminal=getattr(request,'profile_terminal',False))
            row['cold']=not getattr(request,'profile_verified',False);request.profile_verified=True
            if row['terminal_reason']!='none':request.profile_terminal=True
            recorder.current['rounds'].append(row)
        return original_verify(self,request,output_token_ids,**kwargs)
    SpecScheduler.verify_outputs=verify

    name='run_base_scheduler' if unit['mode']=='full' else 'run_spec_scheduler';original_run=getattr(native,name)
    runtime={}
    def timed_run(model,kv_pool,reqs,**kwargs):
        required=sum(r.len_oracle_ctx for r in reqs)
        if required>=kv_pool.capacity*kv_pool.page_size:raise RuntimeError('Insufficient full-batch KV capacity')
        warm=[Request(item['prompt_token_ids'],32) for item in unit['inputs']]
        original_run(model,kv_pool,warm,**kwargs)
        torch.cuda.synchronize();original_seed(unit['seed']);torch.cuda.reset_peak_memory_stats()
        recorder.enabled=True;start=time.perf_counter()
        result=original_run(model,kv_pool,reqs,**kwargs);recorder.finish();recorder.enabled=False
        runtime.update(profile_scheduler_seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        return result
    setattr(native,name,timed_run)
    requests=[Request(item['prompt_token_ids'],cfg['cap']) for item in unit['inputs']]
    start=time.perf_counter()
    outputs=native.run_inference(requests,model_name=MODEL,max_batch_size=unit['batch'],tp_ranks=1,
        mem_fraction=.85,cuda_graph=False,async_cpu=False,kv_cache=unit['mode'],admit_policy='oracle',
        batch_policy='naive',chunk_size=cfg['prefill_chunk_size'],clip_length=unit['context']+cfg['cap'],dtype='bfloat16',
        spec_stride=cfg['k'],budget_ratio=cfg['budget'],num_min_budget=128,temperature=cfg['temperature'])
    runtime.update(total_inference_seconds=time.perf_counter()-start,torch=torch.__version__,cuda=torch.version.cuda,
                   flashinfer=flashinfer.__version__,gpu=torch.cuda.get_device_name())
    a.out.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out/'result.json',dict(fingerprint=plan['fingerprint'],unit=unit,config=cfg,iterations=recorder.rows,
        runtime=runtime,raw_native_outputs=outputs,
        scope='Serial synchronized parent wall spans; nested score/select/rejection CUDA event spans. Eager TP1, naive phase scheduler with bulk initial oracle admission, PyTorch warped sampler. No combined-W4 cost.'))

if __name__=='__main__':main()
