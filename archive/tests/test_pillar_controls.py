"""Native scheduler-method harness for held KV, VERIFY and independent row identity."""
import array,ast,copy,importlib.util,json,sys,types
from pathlib import Path
import numpy as np
import pytest
import torch
from qspec_archive.pillar_controls import groups,suffix_for,allocation_order,audit_rows,audit_native_update,VARIANTS
from qspec_archive.prefix_controls import PROBES
from qspec.real_trace import ProbabilitySnapshot
from test_real_native import Role


ROOT=Path(__file__).resolve().parents[1]


def copy_rows(*,src_tensor,src_start_pos,tgt_tensor,tgt_start_pos,token_num_list):
    for start,dest,n in zip(src_start_pos,tgt_start_pos,token_num_list):
        tgt_tensor[int(dest):int(dest+n)]=src_tensor[int(start):int(start+n)]


def fixture_inputs(tmp_path):
    ids=list(PROBES)+[f'peer{i}' for i in range(6)];records={};scenes={}
    for tag in ('fix1','fix2'):
        run='aligned_real_1p7b_smoke_p29_'+tag
        rows=[dict(entry=dict(observation_id=i,prompt_token_ids=[j+1]*(4+j)),output_ids=list(range(1,17))) for j,i in enumerate(ids)]
        records[run]=rows;scenes[run]={}
        for probe in PROBES:
            order=ids[:] if tag=='fix1' else ids[::-1];layout=[]
            for ident in order:
                r=next(x for x in rows if x['entry']['observation_id']==ident);n=1 if ident==probe else 3
                layout.append(dict(id=ident,n=n,P=len(r['entry']['prompt_token_ids']),kv=len(r['entry']['prompt_token_ids'])+n-1+8,query_rows=9))
            bootstrap=[dict(id=i,kv=0,query_rows=len(next(x for x in rows if x['entry']['observation_id']==i)['entry']['prompt_token_ids'])) for i in order]
            scenes[run][probe]=dict(prediction_scenes={'4':dict(phase='verify',verify_relative_row=3,total_query_rows=72,metadata_phase=int(tag=='fix2'),group=layout)},
                prefill_scenes=[dict(total_query_rows=sum(x['query_rows'] for x in bootstrap),metadata_phase=0,graph_bank=72,group=bootstrap)])
        for i,r in enumerate(rows):
            path=tmp_path/f'{tag}_{i}.npz';np.savez(path,indptr=np.arange(18)*32,indices=np.tile(np.arange(32),17),probabilities=np.full(544,1/32,np.float32))
            r['target_support_file']=str(path)
    return records,scenes


def test_source_specs_preserve_real_slot_history_and_common_causal_suffix(tmp_path):
    records,scenes=fixture_inputs(tmp_path);specs=groups(records,scenes,32)
    assert len(specs)==4
    for s in specs:
        assert [r['observation_id'] for r in s['rows']]==[r['id'] for r in s['prediction_scene']['group']]
        for row in s['rows']:
            future=suffix_for(row,'verify9_future',32)
            assert row['prefix'][:len(row['prompt'])]==row['prompt']
            assert len(row['prefix'])==len(row['prompt'])+row['output_before']-1
            assert future[:4]==row['suffix'][:4] and future[4:]!=row['suffix'][4:]
        assert s['rows'][s['probe_index']]['observation_id']==s['probe']
    records[next(iter(records))][0]['output_ids']=[]
    with pytest.raises(ValueError,match='geometry'):groups(records,scenes,32)


def test_physical_mapping_is_same_for_normal9_and_preallocated_verify9():
    tails=[list(range(100+9*i,109+9*i)) for i in range(8)]
    assert allocation_order(tails,False)==list(range(100,172))
    verify=allocation_order(tails,True)
    assert verify[:8]==tails[0][:8] and verify[-8:]==[r[-1] for r in tails]
    assert set(verify)==set(allocation_order(tails,False))
    with pytest.raises(ValueError):allocation_order([tails[0]]*8,True)


def test_row_tags_detect_permutation_even_if_probabilities_are_identical():
    p=torch.full((72,32),1/32);ptr=list(range(0,73,9))
    good,gathered=audit_rows(p,ptr,copy_rows)
    assert good['snapshot_rows']==72 and gathered.shape==(64,32)
    def wrong(**kw):
        copy_rows(**kw);kw['tgt_tensor'].copy_(kw['tgt_tensor'].flip(0))
    with pytest.raises(ValueError,match='identity'):audit_rows(p,ptr,wrong)


def test_snapshot_ownership_and_overwrite_are_independently_checked():
    p=torch.rand((72,32));p/=p.sum(-1,keepdim=True);snap=ProbabilitySnapshot(p)
    p.zero_()
    with pytest.raises(ValueError,match='Snapshot probability'):audit_rows(p,list(range(0,73,9)),copy_rows,[(snap,9*i,9*(i+1)) for i in range(8)])
    with pytest.raises(ValueError,match='ownership'):audit_rows(torch.full((72,32),1/32),list(range(0,73,9)),copy_rows,[(snap,9*i+1,9*(i+1)) for i in range(8)])


def test_host_snapshot_audit_ignores_non_cpu_default_device_and_dtype():
    p=torch.full((72,32),1/32,dtype=torch.float32,device='cpu')
    old_dtype=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device('meta'):
            result,gathered=audit_rows(p,list(range(0,73,9)),copy_rows)
        assert result['status']=='PASS' and gathered.device.type=='cpu' and torch.equal(gathered,p[:64])
    finally:torch.set_default_dtype(old_dtype)


def native_harness(monkeypatch):
    nvtx=types.SimpleNamespace(range_push=lambda *a:None,range_pop=lambda:None)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None);monkeypatch.setattr(torch.cuda.nvtx,'range_pop',lambda:None)
    buffers={}
    class Cache:
        def __init__(self,pool):self.kv_pool=pool;self.indices=array.array('i');self.len_kv_cache=0
        def allocate_tokens(self,n):
            for _ in range(n):self.indices.append(self.kv_pool.alloc_page())
            self.len_kv_cache+=n
        copy_token_probs=staticmethod(copy_rows)
        @staticmethod
        def gather_token_probs(*,src_tensor_ptrs_host,tgt_tensor,tgt_start_pos,token_num_list):
            for ptr,dest,n in zip(src_tensor_ptrs_host,tgt_start_pos,token_num_list):tgt_tensor[int(dest):int(dest+n)]=buffers[int(ptr)][:int(n)]
    class Pillar(Cache):
        NUM_QO_HEADS=4;NUM_KV_HEADS=2;NUM_LAYERS=2
        draft_kv_indices_tensor_buf=torch.empty((2,2,4096),dtype=torch.int32)
        @classmethod
        def from_kv_cache(cls,source):
            result=cls(source.kv_pool);result.indices=source.indices;result.len_kv_cache=source.len_kv_cache;source.indices=array.array('i')
            return result,{}
    class Request:
        ReqExecType=Role
        def __init__(self,tokens,cap):
            self.token_ids=array.array('i',tokens);self.len_input=len(tokens);self.status=Role.NORMAL;self.kv_cache_ptr=None;self.len_draft_probs=0
        def attach_kv_pool(self,pool):
            self.kv_cache_ptr=Cache(pool);self.draft_probs=torch.empty((16,32),device='cpu');buffers[self.draft_probs.data_ptr()]=self.draft_probs
        @property
        def len_token_ids(self):return len(self.token_ids)
        @property
        def len_kv_cache(self):return self.kv_cache_ptr.len_kv_cache
        @property
        def len_loading_kv_cache(self):return len(self.kv_cache_ptr.indices)
        def retire(self):
            self.kv_cache_ptr.kv_pool._free_gpu.update(self.kv_cache_ptr.indices)
            self.kv_cache_ptr=None;buffers.pop(self.draft_probs.data_ptr());self.draft_probs=None
    def methods(path,cls,names,ns):
        source=path.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name==cls)
        result={}
        for name in names:
            method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name)
            text=ast.get_source_segment(source,method)
            if method.decorator_list:text=''.join('@'+ast.unparse(d)+'\n' for d in method.decorator_list)+text
            exec(compile('from __future__ import annotations\n'+text,str(path),'exec'),ns,result)
        return result
    ns=dict(array=array,np=np,torch=torch,nvtx=nvtx,Request=Request,FullCachePtr=Cache,RejectionSampler=types.SimpleNamespace(MAX_SPEC_LEN=16))
    for n,f in methods(ROOT/'third_party/SparseSpec/serve/request/kv_cache_ptr/pillar.py','PillarCachePtr',['dispatch_prepare_fwd_metadata','concat_selected_indices'],ns).items():setattr(Pillar,n,f)
    class Scheduler:
        def __init__(self,pool,model,**kwargs):
            self._args=kwargs;self.model=model;self.kv_pool=pool;self.async_on=False;self.spec_stride=8;self.spec_cache_class=Pillar
            self.spec_cache_args={};self.rejection_sampler=object()
    for n,f in methods(ROOT/'third_party/SparseSpec/serve/scheduler/spec_scheduler.py','SpecScheduler',['prepare_forward_inputs','update_requests'],ns).items():setattr(Scheduler,n,f)
    class Pool:
        capacity=4096;device='cpu';kv_cache_class=Pillar;vocab_size=32
        def __init__(self):
            self._free_gpu=set(range(self.capacity));self.phase_idx=0
            self._physical_mem_gpu=torch.zeros((2,self.capacity,2,1,2,2),dtype=torch.bfloat16)
        @property
        def num_free_pages(self):return len(self._free_gpu)
        @property
        def phase(self):return self.phase_idx
        def step(self):self.phase_idx^=1
        def alloc_page(self):return self._free_gpu.pop()
        def output_snapshot(self,meta):return dict(dump_logits=torch.zeros((2,2,self.capacity),dtype=torch.float16,device='cpu'))
    pool=Pool()
    class Model:
        def __init__(self):
            self._selected=None;self._registered=None;self.device='cpu';self.calls=0
            self.target=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[]),captured_bsz=np.array([8,72,256]))
        def set_request_roles(self,roles):
            assert all(r in (Role.NORMAL,Role.VERIFY) for r in roles);self._selected=self.target
        def register_input(self,**kw):self._registered=self.target
        def __call__(self,**kw):
            assert self._registered is self.target;self._registered=None;self.calls+=1
            tokens=kw['token_ids'];ptr=kw['token_indptr'];kvptr=kw['all_kv_indptr'];pages=kw['kv_indices'];lens=kw['all_kv_len_arr']
            out=torch.empty((len(tokens),32),dtype=torch.bfloat16,device='cpu')
            for i in range(len(lens)):
                start,end=int(ptr[i]),int(ptr[i+1]);pp=pages[int(kvptr[i]):int(kvptr[i+1])]
                for j,row in enumerate(range(start,end)):
                    pos=int(lens[i])-(end-start)+j;pool._physical_mem_gpu[:,int(pp[pos])]=float(tokens[row])
                    total=pool._physical_mem_gpu[0,pp[:pos+1],0,0,0,0].float().sum()
                    out[row]=-(torch.arange(32,device='cpu').float()-(total%32))**2/20
            return out
    packages={n:types.ModuleType(n) for n in ('serve','serve.request','serve.request.kv_cache_ptr','serve.scheduler')}
    for p in packages.values():p.__path__=[]
    modules={'serve.request.request':types.SimpleNamespace(Request=Request),'serve.request.kv_cache_ptr.base':types.SimpleNamespace(FullCachePtr=Cache),
        'serve.request.kv_cache_ptr.pillar':types.SimpleNamespace(PillarCachePtr=Pillar),'serve.scheduler.spec_scheduler':types.SimpleNamespace(SpecScheduler=Scheduler)}
    for n,m in (packages|modules).items():monkeypatch.setitem(sys.modules,n,m)
    return Model(),pool


@pytest.mark.parametrize('default_device',['cpu','meta'])
def test_actual_native_prepare_update_and_pillar_metadata_all_controls(tmp_path,monkeypatch,default_device):
    records,scenes=fixture_inputs(tmp_path);model,pool=native_harness(monkeypatch)
    s=importlib.util.spec_from_file_location('pillar_worker_test',ROOT/'scripts/pillar_verify_worker.py');worker=importlib.util.module_from_spec(s);s.loader.exec_module(worker)
    baselines={}
    for probe in PROBES:
        path=tmp_path/(probe+'_teacher.npz');np.savez(path,probability=np.full(32,1/32,np.float32));baselines[probe]=str(path)
    plan=dict(fingerprint='test',controls=groups(records,scenes,32),source_records=records,teacher_baselines=baselines,
        native_plan=dict(config=dict(sampling={'temperature':.6,'top_k':20,'top_p':.95},shape={'num_attention_heads':4,'num_key_value_heads':2})))
    with torch.device(default_device):reports=worker.execute_groups(plan,tmp_path,model,pool,{})
    assert len(reports)==4 and pool.num_free_pages==pool.capacity
    for r in reports:
        assert [v['variant'] for v in r['variants']]==list(VARIANTS)
        for v in r['variants']:
            assert v['execution']['M']==72 and v['execution']['bank']==72 and v['snapshot_gather']['status']=='PASS'
            if v['variant']!='normal9':assert v['snapshot_gather']['native_update']['actual_scheduler_update']
        geom=[v['execution']['geometry'] for v in r['variants']]
        assert geom[0]==geom[1]==geom[2] and geom[3]['token_ids']!=geom[0]['token_ids']
        with np.load(tmp_path/r['control']['key']/'verify9.npz') as a,np.load(tmp_path/r['control']['key']/'verify9_future.npz') as b:
            assert np.array_equal(a['probability'],b['probability']) and np.array_equal(a['shared_prefix_kv'],b['shared_prefix_kv'])
    comparisons,sources=worker.compare_outputs(plan,tmp_path,reports)
    assert len(comparisons)==16 and len(sources)==32
    assert all(x['versus_normal']['total_variation']==0 for x in comparisons)
    before=model.calls;worker.execute_groups(plan,tmp_path,model,pool,{})
    assert model.calls==before
    artifact=tmp_path/reports[0]['control']['key']/'verify9.npz';artifact.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='artifact'):worker.execute_groups(plan,tmp_path,model,pool,{})


def test_original_update_boundary_rejects_miswired_target_rows(monkeypatch):
    monkeypatch.setattr(torch.cuda.nvtx,'range_pop',lambda:None)
    expected=torch.arange(64,dtype=torch.float32)[:,None]
    scheduler=types.SimpleNamespace(rejection_sampler=object())
    def wrong(*args):scheduler.rejection_sampler(num_draft_tokens=[8]*8,target_probs=expected.flip(0))
    scheduler.update_requests=wrong;original=scheduler.rejection_sampler
    with pytest.raises(ValueError,match='different target row'):
        audit_native_update(scheduler,dict(token_indptr=list(range(0,73,9))),torch.zeros(72),torch.ones((72,1)),expected)
    assert scheduler.rejection_sampler is original


def test_worker_startup_reaches_actual_resource_validator_with_loader_mode(tmp_path,monkeypatch):
    import qspec.w4_draft as draft
    from test_w4_draft import tiny_config
    spec=importlib.util.spec_from_file_location('pillar_startup_test',ROOT/'scripts/pillar_verify_worker.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    class Validated(Exception):pass
    native=types.ModuleType('serve.run');seen={}
    monkeypatch.setattr(draft,'load_manifest',lambda *a:types.SimpleNamespace(packed_bytes=128))
    def inference(*args,**kwargs):
        budget=draft.reserve_w4_resources(kwargs['draft_weight_manifest'],tiny_config(),kwargs['max_batch_size'],
            kwargs['spec_stride'],mode=kwargs['draft_weight_mode'],reserve_bytes=kwargs['draft_reserve_bytes'])
        seen.update(mode=budget.mode,cache=kwargs['kv_cache'],k=budget.stride)
        raise Validated()
    native.run_inference=inference
    packages={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for m in packages.values():m.__path__=[]
    packages['serve'].run=native
    for n,m in (packages|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    cfg=dict(overlay_files={},overlay_path=str(tmp_path),marlin_proof_files={},model='fake',mem_fraction=.85,
        budget=.05,min_budget=128,draft_manifest='fake')
    plan=dict(native_plan=dict(config=cfg,source_hashes={},units=[dict(arm='bf16_sparse',reserve_bytes=4*1024**3)]))
    with pytest.raises(Validated):worker.run(plan,tmp_path)
    assert seen==dict(mode='bf16_control',cache='pillar',k=8)


@pytest.mark.parametrize('failure',['exit','launch','silent','timeout'])
def test_controller_marks_terminal_worker_failures_and_preserves_timeout_resume(tmp_path,monkeypatch,failure):
    import subprocess
    from scripts import diagnose_pillar_verify as controller
    plan=dict(fingerprint='unit',native_plan=dict(config=dict(overlay_path='overlay')),controls=[])
    monkeypatch.setattr(controller,'make_plan',lambda:plan)
    monkeypatch.setattr(controller,'assert_compute_node',lambda:None)
    monkeypatch.setattr(controller,'build_environment',lambda *a:dict(PYTHONPATH='existing'))
    monkeypatch.setattr(sys,'argv',['diagnose_pillar_verify.py','--out',str(tmp_path)])
    calls=[]
    def run(*a,**kw):
        calls.append(a)
        if failure=='exit':raise subprocess.CalledProcessError(1,a[0])
        if failure=='launch':raise OSError('worker could not start')
        if failure=='timeout':raise subprocess.TimeoutExpired(a[0],2400)
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(controller.subprocess,'run',run)
    if failure=='timeout':
        controller.main();assert (tmp_path/'PAUSED.json').exists() and not (tmp_path/'FAILED.json').exists()
        controller.main();assert len(calls)==2
    else:
        with pytest.raises(Exception):controller.main()
        record=json.loads((tmp_path/'FAILED.json').read_text())
        assert record['fingerprint']=='unit' and record['resumable'] is False
        assert record['error_type']=={'exit':'CalledProcessError','launch':'OSError','silent':'RuntimeError'}[failure]
        with pytest.raises(RuntimeError,match='inspect FAILED'):controller.main()
        assert len(calls)==1
