"""CPU native-method harness: async lookahead/EOS/drain, q wiring and trace completeness."""
import array
import ast
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import MethodType,SimpleNamespace as NS
import time
import numpy as np
import pytest
import torch
from qspec.real_native import RealNativeEngine,retirement_safe_source,terminal_normal
from qspec.real_native_sampling import NativeRealSampler
from qspec.real_sampling import RequestRNG
from qspec.real_trace import ProbabilitySnapshot,save_trace,summarize_real
from qspec.real_workload import RefillPool


class Role(Enum):NORMAL=0;DRAFT=1;VERIFY=2;STALL=3


class FakeRequest:
    ReqExecType=Role
    def __init__(self,slot,entry):
        self.status=Role.NORMAL;self.token_ids=array.array('i',[1,2]);self.len_input=1;self.len_output=3
        self.kv_cache_ptr=NS(length=1)
        self.kv_cache_ptr.allocate_tokens=lambda n:setattr(self.kv_cache_ptr,'length',self.kv_cache_ptr.length+n)
        self.kv_cache_ptr.indices=[slot]
        self.real_entry=entry;self.real_committed=[2];self.real_trace=[(np.array([2],np.int32),np.array([1.],np.float32))]
        self.real_targets={};self.real_q=[];self.real_proposals=[];self.real_q_roles=[];self.real_verify=None;self.real_finish='none';self.real_rng=RequestRNG(200+slot)
    @property
    def len_token_ids(self):return len(self.token_ids)
    @property
    def len_kv_cache(self):return self.kv_cache_ptr.length
    @property
    def prefilled(self):return self.len_token_ids>self.len_input
    def retire(self):self.kv_cache_ptr=None


def native_methods():
    path=Path(__file__).resolve().parents[1]/'third_party/SparseSpec/serve/scheduler/scheduler.py'
    text=path.read_text();tree=ast.parse(text);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BaseScheduler')
    ns=dict(array=array,Request=FakeRequest,torch=torch,List=list,Dict=dict,nvtx=NS(range_push=lambda *x:None,range_pop=lambda:None),
        index_copy=lambda dst,src,src_idx,des_idx:dst.__setitem__(des_idx.long(),src[src_idx.long()]))
    result={}
    for name in ('prepare_forward_inputs','update_requests','update_metadata_device','update_metadata_host'):
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile('from __future__ import annotations\n'+ast.get_source_segment(text,node),str(path),'exec'),ns,result)
    return {name:value for name,value in result.items() if callable(value)}


class FakeStream:
    def synchronize(self):pass
    def wait_stream(self,other):pass
    def record_event(self):return NS(wait=lambda:None)


def full_engine(monkeypatch):
    stream=FakeStream()
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:stream)
    monkeypatch.setattr(torch.cuda,'stream',lambda _:nullcontext())
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    engine=RealNativeEngine.__new__(RealNativeEngine)
    engine.batch=8;engine.k=2;engine.arm='bf16_full';engine.cap=3;engine.eos_ids={5};engine.completed=[];engine.iterations=[]
    engine.warp=dict(temperature=.6,top_k=20,top_p=.95);engine.started=time.perf_counter();engine.max_seconds=30
    engine.pool=RefillPool([dict(observation_id=str(i),source_seed=i) for i in range(8)],8)
    requests=[FakeRequest(i,engine.pool.fill(i)) for i in range(8)]
    model=NS(target=object(),draft=object(),device='cpu',_selected=None,_registered=None,calls=[])
    class Model:
        def __getattr__(self,name):return getattr(model,name)
        def __setattr__(self,name,value):setattr(model,name,value)
        def set_request_roles(self,roles):self._selected=self.target
        def register_input(self,**tensors):self._registered=self._selected
        def __call__(self,**tensors):
            self._registered=None;tokens=tensors['token_ids'].long();self.calls.append(tokens.tolist())
            logits=torch.full((len(tokens),6),-80.,dtype=torch.float32)
            logits[torch.arange(len(tokens)),torch.where(tokens==2,3,5)]=80.
            return logits
    engine.model=Model();engine.kv_pool=NS(num_free_pages=10000,step=lambda:None,output_snapshot=lambda _: {})
    scheduler=NS(active_requests=requests,offload_requests=[],prefilling_request=None,model=engine.model,async_on=True,
        _args=dict(chunk_size=32),sampling_metadata=None,is_request_complete=lambda r,check_idx=-1:terminal_normal(r,engine.eos_ids,engine.cap))
    for name,method in native_methods().items():setattr(scheduler,name,MethodType(method,scheduler))
    engine.scheduler=scheduler;engine.args=dict(chunk_size=32);engine.stream=stream;engine.sampler=NativeRealSampler(engine)
    engine.reset_pipeline();return engine


def test_async_full_native_loop_keeps_eos_and_discards_unused_lookahead(monkeypatch):
    e=full_engine(monkeypatch)
    assert not e.step(e.scheduler)
    assert not e.step(e.scheduler)
    done=e.step(e.scheduler)
    assert len(done)==8 and e.pool.done
    assert e.model.calls==[[2]*8,[3]*8,[5]*8]
    assert all(r.real_committed==[2,3,5] and list(r.token_ids)==[1,2,3,5] and len(r.real_trace)==3 for r in done)
    assert all(r.real_finish=='eos' and not r.real_targets for r in done)


def test_full_boundary_drain_resolves_eos_without_extra_forward(monkeypatch):
    e=full_engine(monkeypatch);e.step(e.scheduler);e.step(e.scheduler);e.drain_full()
    assert e.pool.done and len(e.completed)==8 and len(e.model.calls)==2
    assert all(r.real_committed==[2,3,5] and len(r.real_trace)==3 for r in e.completed)
    assert not e.scheduler.active_requests and e.last_ids is None


def test_normal_completion_never_checks_prompt_eos_or_drops_output_eos():
    r=FakeRequest(0,{});r.token_ids=array.array('i',[5]);r.len_input=1
    assert not terminal_normal(r,{5},3)
    r.token_ids.extend([2,5,-233])
    assert terminal_normal(r,{5},3) and list(r.token_ids)==[5,2,5]
    assert r.real_finish=='eos'


def test_selected_pointer_patch_filters_retired_requests_before_dispatch():
    source='''def update_requests(self):
    remaining_requests=[self.active_requests[1]]
    selected_indices_metadatas=[dict(idx=0,ptr=101),dict(idx=1,ptr=202)]
    return dict(selected_indices_metadatas=selected_indices_metadatas,)
'''
    ns={};exec(retirement_safe_source(source),ns)
    assert ns['update_requests'](NS(active_requests=[object(),object()]))==dict(selected_indices_metadatas=[dict(idx=1,ptr=202)])
    with pytest.raises(ValueError):retirement_safe_source(source.replace('selected_indices_metadatas=selected_indices_metadatas,',''))
    native=(Path(__file__).resolve().parents[1]/'third_party/SparseSpec/serve/scheduler/spec_scheduler.py').read_text()
    compile(retirement_safe_source(native),'<actual native retirement patch>','exec')


def sampler_fixture():
    engine=NS(batch=8,k=2,arm='w4_sparse',warp=dict(temperature=.6,top_k=20,top_p=.95),model=NS(target=object(),draft=object()))
    sampler=NativeRealSampler(engine)
    requests=[NS(status=Role.DRAFT,real_rng=RequestRNG(i),real_q=[],real_proposals=[],real_q_roles=[]) for i in range(8)]
    scheduler=NS(active_requests=requests,async_on=True)
    for _ in range(2):
        sampler.prepare(scheduler,dict(token_indptr=list(range(9))),engine.model.draft)
        sampler(torch.tensor([[1.,2.,3.,0.,0.,0.]]).expand(8,6),None,8)
    q=torch.stack([torch.stack(r.real_q) for r in requests]);tokens=torch.stack([torch.stack(r.real_proposals) for r in requests])
    for r in requests:r.status=Role.STALL
    kwargs=dict(draft_token_ids=tokens.flatten().int(),num_draft_tokens=np.array([2]*8),cu_num_draft_tokens=torch.arange(1,9)*2,
        max_spec_len=10,draft_probs=q.reshape(16,6).clone(),target_probs=q.reshape(16,6).clone(),bonus_token_ids=torch.ones(8,dtype=torch.int32))
    return sampler,requests,kwargs


def test_actual_q_reaches_rejection_and_all_accepted_bonus():
    sampler,requests,kwargs=sampler_fixture();out=sampler.reject(**kwargs)
    assert out.shape==(8,11) and (out[:,2]==1).all() and (out[:,3:]==-1).all()
    assert sampler.sentinel_rounds==8 and all(r.real_first_reject==2 for r in requests)


@pytest.mark.parametrize('mutation',['q','tokens','role'])
def test_actual_q_sentinel_fails_on_distribution_token_or_weight_role_substitution(mutation):
    sampler,requests,kwargs=sampler_fixture()
    if mutation=='q':kwargs['draft_probs'][0]=kwargs['draft_probs'][0].roll(1)
    elif mutation=='tokens':kwargs['draft_token_ids'][0]=(kwargs['draft_token_ids'][0]+1)%6
    else:requests[0].real_q_roles[0]=False
    with pytest.raises((ValueError,RuntimeError)):sampler.reject(**kwargs)


def test_probability_trace_snapshots_reused_buffers_and_retains_large_ties(tmp_path):
    p=torch.full((2,100),.01);snapshot=ProbabilitySnapshot(p);p.zero_();rows=snapshot.materialize()
    assert all(len(ids)==100 and np.isclose(values.sum(),1.) for ids,values in rows)
    assert snapshot.materialize() is rows and snapshot.full is None
    save_trace(tmp_path/'trace.npz',rows);saved=np.load(tmp_path/'trace.npz')
    assert saved['indptr'].tolist()==[0,100,200] and len(saved['probabilities'])==200


def test_real_summary_exposes_fillers_and_rejects_partial_or_shrunken_decode():
    complete=[dict(entry=dict(scored=True,observation_id='a',prompt_token_ids=[9]*10),output_ids=[1,2])]
    tails=[dict(entry=dict(scored=False,prompt_token_ids=[9]*20),output_ids=[3])]
    iterations=[dict(phase='draft',batch=8,contexts=[100]*8)]
    rounds=[dict(appended=2,accepted=1,proposed=2)]
    r=summarize_real(complete,tails,rounds,iterations,2.,8,1)
    assert r['output_tokens_per_second']==1.5 and r['scored_output_tokens_per_second']==1. and r['filler_tokens']==1 and r['E_R']==2.
    with pytest.raises(ValueError):summarize_real(complete,tails,rounds,iterations,2.,8,2)
    with pytest.raises(ValueError):summarize_real(complete,tails,rounds,[dict(phase='draft',batch=7,contexts=[100]*7)],2.,8,1)
