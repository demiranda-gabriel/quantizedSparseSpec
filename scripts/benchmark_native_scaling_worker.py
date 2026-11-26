"""GPU-only P2 scaling worker; native source checkout is never edited."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT, atomic_json
from qspec.native_scaling import classify, logical_output_slots, prompt_ids, requirements, summarize_window
from qspec.sparsespec_build import assert_compute_node, assert_cuda_major, source_revisions
from qspec.sparsespec_check import fingerprint


class WindowComplete(Exception):
    pass


def kernel_smoke(torch, cfg):
    """Reuse upstream BF16 reference checks with the actual expanded address strides."""
    path=PROJECT/'code/third_party/SparseSpec/serve/tests/test-batch-topk-attention.py'
    spec=importlib.util.spec_from_file_location('p2_capacity_reference',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    original=module.BatchTopKAttention
    def factory(*args,**kwargs):
        kwargs.update(MAX_TOTAL_DRAFT_KV_LEN=cfg['draft_capacity'], MAX_TOTAL_VERIFY_KV_LEN=cfg['verify_capacity'])
        return original(*args,**kwargs)
    module.BatchTopKAttention=factory
    shape=cfg['shape']
    kw=dict(batch_size=8,page_block_size=1,num_kv_heads=shape['num_key_value_heads'],
            num_qo_heads=shape['num_attention_heads'],head_dim=shape['head_dim'],test_dtype=torch.bfloat16,device='cuda')
    for stride in cfg['kernel_reference_strides']:
        module.run_attention_attention_check(spec_stride=stride,**kw)
        module.run_score_rematerialize_check(spec_stride=stride,**kw)
    from serve.attention.backend import BatchTopKWrapper
    extent=cfg['verify_capacity'];heads=shape['num_key_value_heads']
    topk=BatchTopKWrapper(MAX_TOTAL_VERIFY_KV_LEN=extent,MAX_DRAFT_KV_LEN=256)
    scores=torch.zeros((heads,extent),dtype=torch.float16,device='cuda')
    scores[:,-1024:]=torch.arange(1024,device='cuda',dtype=torch.float32).to(torch.float16)
    idx=torch.arange(1024,device='cuda',dtype=torch.int32)
    i32=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    _,selected=topk.run(scores,idx,i32([extent-1024]),i32([0]),i32([1024]),i32([128]),1)
    torch.testing.assert_close(selected[0,:,:128].sort(-1).values,
                               torch.arange(896,1024,device='cuda',dtype=torch.int32).expand(heads,-1),rtol=0,atol=0)
    torch.cuda.synchronize()
    return dict(status='kernel_gate_pass',attention='upstream BF16 reference',score='upstream BF16 reference',
                topk='exact indices at tail of expanded score extent',draft_capacity=cfg['draft_capacity'],verify_capacity=extent,
                verified_query_strides=cfg['kernel_reference_strides'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--unit',required=True)
    parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());cfg=plan['config']
    assert fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})==plan['fingerprint']
    for name,sha in plan['source_hashes'].items():
        root=PROJECT/'code' if name.startswith('third_party/') else Path(__file__).resolve().parents[1]
        if fingerprint((root/name).read_text())!=sha:raise ValueError(f'Changed source:{name}')
    assert source_revisions(PROJECT/'code/third_party')==cfg['source_revisions']
    if not __debug__:raise RuntimeError('Assertions must remain enabled')
    unit=next(u for u in plan['units'] if u['name']==a.unit)
    import torch
    import flashinfer
    assert_cuda_major(torch.version.cuda,Path(os.environ['CUDA_HOME']))
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(8,0)
    assert Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai')
    a.out.mkdir(parents=True,exist_ok=True)
    def save(result):
        result.update(unit=unit,fingerprint=plan['fingerprint'],configuration=cfg)
        atomic_json(a.out/'result.json',result)
    if unit['mode']=='kernel_smoke':save(kernel_smoke(torch,cfg));return
    b,L,k=unit['batch'],unit['context'],unit['k'];shape=cfg['shape']
    required=requirements(b,L,cfg['decode_tokens'],cfg['warmup_tokens'],k)
    kvbytes=4*shape['num_hidden_layers']*shape['num_key_value_heads']*shape['head_dim']
    total_memory=torch.cuda.get_device_properties(0).total_memory
    capacity=int((total_memory*cfg['mem_fraction']-cfg['nominal_model_bytes'])/kvbytes)
    preflight=dict(required_tokens=required['tokens'],estimated_native_capacity=capacity,
                   gpu_total_bytes=total_memory,kv_bytes_per_token=kvbytes)
    if required['tokens']>=capacity:
        save(dict(status='skipped_pool_capacity',preflight=preflight));return
    if unit['mode']=='pillar' and required['tokens']>=min(cfg['draft_capacity'],cfg['verify_capacity']):
        save(dict(status='skipped_index_capacity',preflight=preflight));return
    import serve.run as native
    from serve.model.graph_model import CUDAGraphModelWrapper
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from serve.request.request import Request
    from serve.sampling.sampler import Sampler
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler
    from qspec.native_phases import admit_oracle_batch
    from qspec.spec import warp_probs
    # Same two constants as the stored patch, before any metadata/JIT/graph construction.
    PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN=cfg['draft_capacity']
    PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN=cfg['verify_capacity']
    original_seed=native.setup_seed;native.setup_seed=lambda _:original_seed(unit['seed'])
    original_admit=BaseScheduler.admit_requests
    BaseScheduler.admit_requests=lambda self,pending:admit_oracle_batch(self,pending,original_admit)
    original_add=SpecScheduler.add_request
    def add_request(self,request,is_restore=False):
        original_add(self,request,is_restore=is_restore)
        if not is_restore and unit['scheduler']=='greedy':
            # Bulk admission otherwise gives every NORMAL request the same initial phase. Preserve
            # native steady transitions, but balance synthetic startup phases deterministically.
            request.cur_spec_idx=(len(self.active_requests)-1)%k
            request.initial_idx=request.cur_spec_idx
    SpecScheduler.add_request=add_request
    original_init=BaseScheduler.__init__
    def init(self,*args,**kwargs):
        kwargs['eos_token_id']=[]
        original_init(self,*args,**kwargs)
    BaseScheduler.__init__=init
    # No request may retire inside the fixed-active-batch diagnostic window.
    BaseScheduler.is_request_complete=lambda *args,**kwargs:False
    SpecScheduler.is_request_complete=lambda *args,**kwargs:False
    def sample(self,logits,sampling_metadata,clip_length):
        probs=warp_probs(logits[:clip_length],0.,cfg['top_k'],cfg['top_p'])
        return probs.argmax(-1),probs
    Sampler.forward=sample
    state=dict(enabled=False,rows=[],rounds=[],current=None,model=None,total_iterations=0)
    def prepare_wrapper(original):
        def prepare(self,*args,**kwargs):
            state['total_iterations']+=1
            limit=L//max(1,cfg['prefill_query_cap']//b)+(cfg['decode_tokens']+cfg['warmup_tokens'])*(k+2)+1024
            if state['total_iterations']>limit:raise RuntimeError('No progress within bounded synthetic loop budget')
            entered=time.perf_counter()
            row=state['current']
            if row is not None:
                row['host_loop_ms']=(entered-row.pop('_start'))*1000
                state['rows'].append(row);state['current']=None
            active=self.active_requests
            slots=[logical_output_slots(r) for r in active]
            ready=len(active)==b and all(r.prefilled for r in active)
            if state['enabled']:
                if not ready:raise RuntimeError('Lost constant active batch')
                if max(s-t for s,t in zip(slots,state['start_slots']))>=cfg['decode_tokens']:
                    torch.cuda.synchronize();state.update(end=time.perf_counter(),end_slots=slots)
                    raise WindowComplete()
            elif ready and max(slots)>=cfg['warmup_tokens']:
                torch.cuda.synchronize();state.update(enabled=True,start=time.perf_counter(),start_slots=slots,model=self.model)
            if state['enabled']:
                counts=dict(Counter(r.status.name for r in active))
                state['current']=dict(_start=time.perf_counter(),phase=classify(counts,unit['mode']),
                    request_phases=counts,context_min=min(r.len_kv_cache for r in active),
                    context_max=max(r.len_kv_cache for r in active),forward_queries=0,captured_queries=0,
                    padded_queries=0,model_device_ms=None)
            if slots and max(slots)>required['output_bound']-k-2:
                raise RuntimeError('Synthetic output exceeded the reserved context bound')
            # Conservative host guards before concat or generated score-address kernels can execute.
            if unit['mode']=='pillar':
                draft=sum(r.len_loading_kv_cache+1 for r in active if r.status.name=='DRAFT')
                verify=sum(r.len_kv_cache+1 for r in active if r.status.name=='VERIFY')
                if draft>=cfg['draft_capacity'] or verify>=cfg['verify_capacity']:
                    raise RuntimeError(f'Index bound would be exceeded:{draft}/{verify}')
            return original(self,*args,**kwargs)
        return prepare
    BaseScheduler.prepare_forward_inputs=prepare_wrapper(BaseScheduler.prepare_forward_inputs)
    SpecScheduler.prepare_forward_inputs=prepare_wrapper(SpecScheduler.prepare_forward_inputs)
    original_forward=CUDAGraphModelWrapper.forward
    def forward(self,*args,**kwargs):
        row=state['current']
        if row is None:return original_forward(self,*args,**kwargs)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        before=(int(self.num_captured_tokens),int(self.num_padded_tokens))
        start.record();result=original_forward(self,*args,**kwargs);end.record()
        row.update(forward_queries=int(kwargs['token_ids'].shape[0]),
                   captured_queries=int(self.num_captured_tokens)-before[0],
                   padded_queries=int(self.num_padded_tokens)-before[1],_events=(start,end))
        return result
    CUDAGraphModelWrapper.forward=forward
    original_verify=SpecScheduler.verify_outputs
    def verify(self,request,output_token_ids,**kwargs):
        if state['enabled']:
            state['rounds'].append(dict(proposed=request.len_draft_probs,appended=len(output_token_ids)))
        return original_verify(self,request,output_token_ids,**kwargs)
    SpecScheduler.verify_outputs=verify
    ids=[prompt_ids(L,shape['vocab_size'],unit['seed']+i) for i in range(b)]
    requests=[Request(tokens,required['output_bound']) for tokens in ids]
    try:
        native.run_inference(requests,model_name=cfg['model'],max_batch_size=b,tp_ranks=1,
            mem_fraction=cfg['mem_fraction'],cuda_graph=True,async_cpu=True,kv_cache=unit['mode'],
            admit_policy='oracle',batch_policy=unit['scheduler'],chunk_size=max(1,cfg['prefill_query_cap']//b),
            clip_length=L+required['output_bound'],dtype='bfloat16',spec_stride=k,budget_ratio=cfg['budget'],
            num_min_budget=cfg['min_budget'],temperature=0.,result_dir=None)
    except WindowComplete:
        pass
    else:
        raise RuntimeError('Native run ended before the measurement window')
    for row in state['rows']:
        events=row.pop('_events',None)
        if events:row['model_device_ms']=events[0].elapsed_time(events[1])
    result=summarize_window(unit,state['rows'],state['end']-state['start'],state['start_slots'],state['end_slots'],state['rounds'],b)
    result.update(iteration_records=state['rows'],preflight=preflight,
                  captured_banks=state['model'].captured_bsz.tolist(),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                  flashinfer=flashinfer.__version__,strict_correctness='FAIL unchanged; synthetic speed diagnostic only')
    save(result)


if __name__=='__main__':main()
