"""CPU checks for the w4_full arm: full-context DRAFT attention, W4 sentinels and planner options."""
import array
import ast
import importlib.util
import re
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from qspec.full_draft_cache import DRAFT_ATTENTION,FullDraftInvariantError,install_full_draft_attention
from qspec.real_modes_sampling import ModeSampler,W4_DRAFT_ARMS
from qspec.real_profile import ComponentProfile
from qspec.real_sampling import RequestRNG
from qspec.real_selection import SelectionBoundsError,selection_rows

CODE=Path(__file__).resolve().parents[1]
PILLAR=CODE/'third_party/SparseSpec/serve/request/kv_cache_ptr/pillar.py'
BACKEND=CODE/'third_party/SparseSpec/serve/attention/backend.py'


class Status(Enum):
    NORMAL=0;DRAFT=1;VERIFY=2;STALL=3


Request=NS(ReqExecType=Status)


def native_layout():
    def refuse(*a,**k):raise AssertionError('Native sparse method used')
    class FakePillar:
        _INITIALIZED=0;NUM_LAYERS=2;NUM_KV_HEADS=1;NUM_QO_HEADS=4
        draft_kv_indices_tensor_buf=torch.zeros((2,1,64),dtype=torch.int32)
        get_select_metadata=refuse
        dispatch_prepare_fwd_metadata=classmethod(refuse)
        dispatch_attn_fwd=classmethod(refuse)
        dispatch_update_selected_indices=classmethod(refuse)
    return FakePillar


class Ptr:
    def __init__(self,n,loading=None,selected=0):
        self.indices=array.array('i',range(100,100+n));self.len_kv_cache=n;self.page_size=1
        self.len_loading_indices=n if loading is None else loading;self.len_selected_indices_gpu=selected;self.selected_indices_ptr=4321


class Req:
    def __init__(self,status,ptr):self.status=status;self.kv_cache_ptr=ptr
    @property
    def len_loading_kv_cache(self):
        if self.status in (Status.NORMAL,Status.VERIFY):return len(self.kv_cache_ptr.indices)
        if self.status==Status.DRAFT:return self.kv_cache_ptr.len_loading_indices
        return 0


def batch(status,lengths,**ptr_kwargs):
    requests=[Req(status,Ptr(n,**ptr_kwargs)) for n in lengths];ptr=[0]
    for r in requests:ptr.append(ptr[-1]+len(r.kv_cache_ptr.indices))
    host=dict(all_kv_indptr=array.array('i',ptr),kv_len_arr=array.array('i',[r.len_loading_kv_cache for r in requests]),
              token_indptr=array.array('i',[i*(5 if status==Status.VERIFY else 1) for i in range(len(requests)+1)]))
    tensors=dict(all_kv_indices=torch.arange(ptr[-1],dtype=torch.int32))
    return requests,host,tensors


def installed():
    cls=native_layout();record,replaced=install_full_draft_attention(cls,Request);return cls,record,replaced


def test_install_replaces_exact_native_methods_and_refuses_misuse():
    cls,record,replaced=installed()
    assert record['draft_attention']==DRAFT_ATTENTION==cls.FULL_DRAFT_ATTENTION
    assert set(replaced)==set(record['replaced_methods'])=={'get_select_metadata','dispatch_prepare_fwd_metadata','dispatch_attn_fwd','dispatch_update_selected_indices'}
    with pytest.raises(RuntimeError,match='already installed'):install_full_draft_attention(cls,Request)
    late=native_layout();late._INITIALIZED=1
    with pytest.raises(RuntimeError,match='before cache class initialization'):install_full_draft_attention(late,Request)
    changed=native_layout();del changed.dispatch_attn_fwd
    with pytest.raises(RuntimeError,match='layout changed'):install_full_draft_attention(changed,Request)
    assert all(name in vars(cls) for name in record['replaced_methods'])
    # The real native class still has exactly the methods we replace.
    tree=ast.parse(PILLAR.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PillarCachePtr')
    assert set(record['replaced_methods'])<={n.name for n in node.body if isinstance(n,ast.FunctionDef)}


def test_selection_keeps_whole_context_without_budget_or_selected_tokens():
    cls,_,_=installed();ptr=Ptr(9000,loading=7,selected=5)
    meta=cls.get_select_metadata(ptr,num_accepted_tokens=3,budget_ratio=.05,num_min_budget=128)
    assert meta=={'ptr':4321,'num_selected_tokens':0,'num_effective_kv_len':9000-4}
    assert ptr.len_loading_indices==9000 and ptr.len_selected_indices_gpu==0
    bad=Ptr(10);bad.len_kv_cache=11
    with pytest.raises(FullDraftInvariantError):cls.get_select_metadata(bad,num_accepted_tokens=0)


@pytest.mark.parametrize('status',[Status.DRAFT,Status.VERIFY,Status.NORMAL])
def test_every_row_uses_full_kv_tag_and_complete_index_extents(status):
    cls,_,_=installed();requests,host,tensors=batch(status,[35,64,129])
    cls.dispatch_prepare_fwd_metadata(input_metadata=host,input_metadata_tensors=tensors,active_requests=requests,device='cpu')
    assert list(host['request_type'])==[0,0,0] and tensors['request_type'].tolist()==[0,0,0]
    assert list(host['kv_indptr'])==list(host['all_kv_indptr'])==tensors['kv_indptr'].tolist()
    assert host['dump_logits_len']==host['flatten_indices_len']==0==tensors['flatten_indices_len']
    assert tensors['flatten_indices'] is cls.draft_kv_indices_tensor_buf and tensors['kv_indices'] is tensors['all_kv_indices']
    assert list(host['verify_kv_indptr'])==[0,0,0]


@pytest.mark.parametrize('mutation',['sparse_loading','selected','kv_len'])
def test_sparse_draft_state_is_rejected_before_launch(mutation):
    cls,_,_=installed()
    requests,host,tensors=batch(Status.DRAFT,[35,64],**(dict(loading=20) if mutation=='sparse_loading' else dict(selected=3) if mutation=='selected' else {}))
    if mutation=='kv_len':host['kv_len_arr'][1]-=1
    with pytest.raises(FullDraftInvariantError):
        cls.dispatch_prepare_fwd_metadata(input_metadata=host,input_metadata_tensors=tensors,active_requests=requests,device='cpu')


def native_prepare():
    """The unchanged native Pillar method, executed with CPU stand-ins."""
    text=PILLAR.read_text();cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='PillarCachePtr')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_prepare_fwd_metadata')
    namespace=dict(array=array,torch=torch,nvtx=NS(range_push=lambda *a:None,range_pop=lambda:None),Request=Request)
    exec(ast.get_source_segment(text,node),namespace)
    layout=native_layout();layout.concat_selected_indices=staticmethod(lambda *a:a[3])
    return classmethod(namespace['dispatch_prepare_fwd_metadata']).__get__(None,layout)


@pytest.mark.parametrize('status',[Status.VERIFY,Status.NORMAL])
def test_full_rows_match_native_normal_verify_kv_extents(status):
    cls,_,_=installed();ours=batch(status,[35,64,129]);native=batch(status,[35,64,129])
    cls.dispatch_prepare_fwd_metadata(input_metadata=ours[1],input_metadata_tensors=ours[2],active_requests=ours[0],device='cpu')
    native_prepare()(input_metadata=native[1],input_metadata_tensors=native[2],active_requests=native[0],device='cpu')
    assert list(ours[1]['kv_indptr'])==list(native[1]['kv_indptr'])
    assert list(native[1]['request_type'])==[status.value]*3


def test_native_core_kernel_only_redirects_draft_tag():
    """Tag 0 and VERIFY tag 2 share the core attention branch; only tag 1 reads sparse indices."""
    tree=ast.parse(BACKEND.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BatchTopKAttention')
    core=next(n.value.value for n in cls.body if isinstance(n,ast.AnnAssign) and n.target.id=='core_variant_decl')
    assert re.findall(r'request_type\s*==\s*\d',core)==['request_type == 1']
    assert 'dump_logits' not in core


def test_attention_forward_skips_unused_score_dump():
    cls,_,_=installed();calls=[]
    class Core:
        def run_attention(self,*args):calls.append(args);return 'out','lse'
        def rematerialize_scores(self,*a):raise AssertionError('score dump launched')
    meta=dict(kv_indices='kv',flatten_indices=['f0','f1'],request_type='tags')
    out=cls.dispatch_attn_fwd(wrappers=[Core(),None],attn_fwd_metadata=meta,kv_pool=NS(vanilla_backend=False,_physical_mem_gpu=['m0','m1']),q='q',layer_idx=1)
    assert out=='out' and calls==[('q','m1','kv','f1','tags')]


def test_selection_guard_sees_no_verify_source_and_never_runs_topk():
    cls,_,_=installed();requests,host,tensors=batch(Status.VERIFY,[35,64])
    cls.dispatch_prepare_fwd_metadata(input_metadata=host,input_metadata_tensors=tensors,active_requests=requests,device='cpu')
    metas=[dict(cls.get_select_metadata(r.kv_cache_ptr,num_accepted_tokens=2),idx=i,prev_idx=i) for i,r in enumerate(requests)]
    assert selection_rows(None,metas,{},host,requests,NS(device='cpu'))==([],0)
    cls.dispatch_update_selected_indices(wrappers=None,selected_indices_metadatas=metas,spec_cache_args={},input_metadata=host,device='cpu')
    metas[0]['num_selected_tokens']=5
    with pytest.raises(SelectionBoundsError):selection_rows(None,metas,{},host,requests,NS(device='cpu'))
    with pytest.raises(FullDraftInvariantError):
        cls.dispatch_update_selected_indices(wrappers=None,selected_indices_metadatas=metas,spec_cache_args={},input_metadata=host,device='cpu')


def draft_sampler(arm,timing_only=False):
    engine=NS(batch=4,k=2,arm=arm,warp=dict(temperature=.6,top_k=20,top_p=.95),model=NS(target=object(),draft=object()),
              prof=ComponentProfile(False),timing_only=timing_only)
    requests=[NS(status=NS(name='DRAFT'),real_rng=RequestRNG(i),real_q=[],real_proposals=[],real_q_roles=[]) for i in range(4)]
    return ModeSampler(engine),engine,NS(active_requests=requests,async_on=True)


@pytest.mark.parametrize('timing_only',[False,True])
def test_w4_full_proposals_must_come_from_packed_draft_wrapper(timing_only):
    assert 'w4_full' in W4_DRAFT_ARMS and 'w4_sparse' in W4_DRAFT_ARMS
    sampler,engine,scheduler=draft_sampler('w4_full',timing_only)
    sampler.prepare(scheduler,dict(token_indptr=list(range(5))),engine.model.target)
    with pytest.raises(RuntimeError,match='W4 proposals used a target wrapper'):sampler(torch.randn((4,32)).bfloat16(),None,4)
    sampler.prepare(scheduler,dict(token_indptr=list(range(5))),engine.model.draft)
    sampler(torch.randn((4,32)).bfloat16(),None,4)
    assert all(r.real_q_roles==([] if timing_only else [True]) for r in scheduler.active_requests)


def test_w4_full_rejection_requires_role_sentinel():
    sampler,engine,scheduler=draft_sampler('w4_full')
    for _ in range(2):
        sampler.prepare(scheduler,dict(token_indptr=list(range(5))),engine.model.draft);sampler(torch.randn((4,32)).bfloat16(),None,4)
    scheduler.active_requests[1].real_q_roles[0]=False
    for r in scheduler.active_requests:r.status=NS(name='STALL')
    q=torch.stack([torch.stack(r.real_q) for r in scheduler.active_requests]);ids=torch.stack([torch.stack(r.real_proposals) for r in scheduler.active_requests])
    with pytest.raises(RuntimeError,match='Missing W4 role sentinel'):
        sampler.reject(draft_token_ids=ids.flatten().int(),num_draft_tokens=[2]*4,cu_num_draft_tokens=None,max_spec_len=10,
            draft_probs=q.reshape(8,32),target_probs=q.reshape(8,32),bonus_token_ids=torch.zeros(4,dtype=torch.int32))


def planner():
    spec=importlib.util.spec_from_file_location('benchmark_real_8b_under_test',CODE/'scripts/benchmark_real_8b.py')
    # The script installs the versioned manifest loader on qspec.w4_draft at import; undo it so other tests see the original.
    from qspec import w4_draft
    original=w4_draft.load_manifest
    module=importlib.util.module_from_spec(spec)
    try:spec.loader.exec_module(module)
    finally:w4_draft.load_manifest=original
    return module


def test_planner_arms_and_budget_options():
    m=planner()
    assert m.parse_arms('bf16_full,bf16_sparse,w4_sparse')==m.DEFAULT_ARMS
    assert m.parse_arms('w4_full,bf16_full')==('bf16_full','w4_full')
    for bad in ('','w4_full,w4_full','w4_dense'):
        with pytest.raises(ValueError):m.parse_arms(bad)
    m.check_budget(.05,128,m.DEFAULT_ARMS,16384+400)
    m.check_budget(1.,128,('bf16_full','w4_full'),20000)  # no sparse arm: native selected buffer unused
    for args in ((0.,128),(1.5,128),(.05,0),(.05,6144),(.05,128.)):
        with pytest.raises(ValueError):m.check_budget(*args,m.DEFAULT_ARMS,4096)
    with pytest.raises(ValueError,match='selected-buffer'):m.check_budget(.5,128,('w4_sparse',),16384)
