"""Fixed-prefix factor isolation and independent topk ordering/membership checks."""
import copy
import numpy as np
import pytest
from qspec_archive.prefix_controls import specs,input_suffix,kv_difference,PROBES,VARIANTS
from qspec_archive.selection_repeat import row_scores,evidence


def fixtures():
    first='aligned_real_1p7b_smoke_p29_fix1';second='aligned_real_1p7b_smoke_p29_fix2'
    ids=list(PROBES)+[f'companion{i}' for i in range(6)]
    records=[dict(entry=dict(observation_id=ident,prompt_token_ids=[1,2,3,4]),output_ids=[5,6,7,8,9]) for ident in ids]
    scenes={run:{probe:dict(prediction_scenes={'4':{'group':[dict(id=i) for i in ids]}},
        prefill_scenes=[dict(group=[dict(id=i,kv=0,query_rows=4) for i in ids],metadata_phase=0,total_query_rows=32,graph_bank=72)]) for probe in PROBES} for run in (first,second)}
    return {first:copy.deepcopy(records),second:copy.deepcopy(records)},scenes


def test_control_spec_factors_hold_prefix_and_companion_geometry_fixed():
    records,scenes=fixtures();controls=specs(records,scenes)
    assert len(controls)==18
    for probe in PROBES:
        group={s['variant']:s for s in controls if s['probe']==probe};base=group['repeat0']
        assert set(group)==set(VARIANTS) and base['rows'][0]['observation_id']==probe
        assert base['rows']==group['repeat1']['rows']
        for variant in ('prefill_eager','prefill_graph256','dense9','phase1'):
            assert group[variant]['rows']==base['rows']
        assert group['phase1']['final_phase']==1 and group['dense9']['final_queries']==9
        changed=group['neighbors_tokens']['rows'];assert changed[0]==base['rows'][0]
        assert all(len(a['prompt'])==len(b['prompt']) for a,b in zip(changed,base['rows']))
        assert all(a['prompt']!=b['prompt'] for a,b in zip(changed[1:],base['rows'][1:]))
        assert group['bootstrap_fix1']['bootstrap']['rows'][0]['prompt']==[1,2,3,4]


def test_control_refuses_distinct_conditioning_prefixes():
    records,scenes=fixtures();list(records.values())[1][0]['output_ids'][2]=99
    with pytest.raises(ValueError,match='conditioning prefix'):specs(records,scenes)


def test_one_and_nine_query_mapping_predict_same_row4_history():
    row=dict(continuation=[5,6,7,8])
    single,pos1=input_suffix(row,1);dense,pos9=input_suffix(row,9)
    assert single==[8] and pos1==0 and dense[:4]==[5,6,7,8] and pos9==3 and dense[4:]==[0]*5
    with pytest.raises(ValueError):input_suffix(row,4)


def test_kv_bitwise_comparison_does_not_treat_bf16_bits_as_integers():
    a=np.full((2,3),0x3f80,dtype=np.uint16);b=a.copy();b[1,0]=0x4000
    r=kv_difference(a,b)
    assert r['changed_elements']==1 and r['max_abs']==1. and r['by_layer'][1]['max_abs']==1.
    assert kv_difference(a,a)['bitwise_equal']
    with pytest.raises(ValueError):kv_difference(a,b[:1])


def test_selection_order_can_vary_with_correct_same_winner_set():
    scores=[row_scores('distinct',5)];a=np.array([[[[2,3,4,-777]]]],np.int32);b=a.copy();b[0,0,0,:3]=[4,2,3]
    x=evidence(a,scores,[0],[3]);y=evidence(b,scores,[0],[3])
    assert x['ordered_sha256']!=y['ordered_sha256'] and x['set_sha256']==y['set_sha256']


def test_cutoff_tie_membership_can_vary_while_topk_is_valid():
    scores=[np.array([1,1,1,2],np.float16)]
    a=np.array([[[[0,3,-777]]]],np.int32);b=np.array([[[[2,3,-777]]]],np.int32)
    assert evidence(a,scores,[0],[2])['set_sha256']!=evidence(b,scores,[0],[2])['set_sha256']


@pytest.mark.parametrize('ids',[[2,3,3,-777],[1,3,4,-777],[2,3,9,-777],[2,3,4,0]])
def test_membership_range_duplicates_and_tail_are_not_waived(ids):
    with pytest.raises(ValueError):evidence(np.array([[[ids]]],np.int32),[row_scores('distinct',5)],[0],[3])


def test_cutoff_tie_does_not_allow_missing_a_strict_winner():
    with pytest.raises(ValueError,match='omitted'):evidence(np.array([[[[0,1]]]],np.int32),[np.array([1,1,2],np.float16)],[0],[2])


def test_teacher_executes_all_controls_and_releases_kv_with_real_native_prepare(tmp_path,monkeypatch):
    import array,importlib.util,json,sys,types
    from pathlib import Path
    import torch
    from test_real_native import native_methods,Role
    records,scenes=fixtures()
    for run in scenes.values():
        for value in run.values():value['prefill_scenes'][0]['graph_bank']=None
    for j,rows in enumerate(records.values()):
        for r in rows:
            path=tmp_path/f'{j}_{r["entry"]["observation_id"]}.npz'
            np.savez(path,indptr=np.arange(6)*32,indices=np.tile(np.arange(32),5),probabilities=np.full(160,1/32,np.float32))
            r['target_support_file']=str(path)
    controls=specs(records,scenes);pool=types.SimpleNamespace(capacity=512,device='cpu',phase_idx=0,_free_gpu=set(range(512)),
        _physical_mem_gpu=torch.zeros((2,512,2,1,1,2),dtype=torch.bfloat16))
    class Pool:
        def __getattr__(self,name):return getattr(pool,name)
        def __setattr__(self,name,value):setattr(pool,name,value)
        @property
        def phase(self):return pool.phase_idx
        @property
        def num_free_pages(self):return len(pool._free_gpu)
        def step(self):pool.phase_idx^=1
    physical=Pool()
    class Cache:
        def __init__(self):self.indices=[];self.length=0
        def allocate_tokens(self,n):
            for _ in range(n):self.indices.append(physical._free_gpu.pop())
            self.length+=n
    class Request:
        ReqExecType=Role
        def __init__(self,tokens,cap):self.token_ids=array.array('i',tokens);self.status=Role.NORMAL;self.kv_cache_ptr=None
        def attach_kv_pool(self,p):self.kv_cache_ptr=Cache()
        @property
        def len_token_ids(self):return len(self.token_ids)
        @property
        def len_kv_cache(self):return self.kv_cache_ptr.length
        def retire(self):physical._free_gpu.update(self.kv_cache_ptr.indices);self.kv_cache_ptr=None
    prepare=native_methods()['prepare_forward_inputs']
    class Scheduler:
        prepare_forward_inputs=prepare
        def __init__(self,pool,model,**kwargs):self._args=kwargs;self.model=model;self.async_on=False
    class Model:
        def __init__(self):
            self._selected=None;self._registered=None;self.device='cpu';self.target_weight_snapshot={};self.calls=0
            self.target=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[]),captured_bsz=np.array([8,72,256]),
                eager_runner=self.execute,graph_runners={b:[self.execute,self.execute] for b in (8,72,256)})
        def set_request_roles(self,roles):assert all(r==Role.NORMAL for r in roles);self._selected=self.target
        def register_input(self,**kwargs):self._registered=self.target
        def __call__(self,**kwargs):self._registered=None;return self.execute(**kwargs)
        def execute(self,**kw):
            self.calls+=1;token=kw['token_ids'];out=torch.empty((len(token),32),dtype=torch.bfloat16)
            ptr=kw['token_indptr'];kvptr=kw['kv_indptr'];pages=kw['kv_indices'];lens=kw['kv_len_arr']
            for i in range(len(lens)):
                start,end=map(int,(ptr[i],ptr[i+1]));length=int(lens[i]);pp=pages[int(kvptr[i]):int(kvptr[i+1])]
                for j,row in enumerate(range(start,end)):
                    pos=length-(end-start)+j;page=int(pp[pos]);physical._physical_mem_gpu[:,page]=float(token[row])
                    prefix=physical._physical_mem_gpu[0,pp[:pos+1],0,0,0,0].float().sum()
                    out[row]=torch.arange(32).float()+prefix/100
            return out
    model=Model();native=types.ModuleType('serve.run')
    def inference(*args,**kwargs):return native.run_base_scheduler(model,physical,[],**kwargs)
    native.run_inference=inference
    packages={name:types.ModuleType(name) for name in ('serve','serve.request','serve.scheduler','serve.model')}
    for package in packages.values():package.__path__=[]
    packages['serve'].run=native
    modules={'serve.run':native,'serve.request.request':types.SimpleNamespace(Request=Request),
        'serve.scheduler.scheduler':types.SimpleNamespace(BaseScheduler=Scheduler),
        'serve.model.w4_draft':types.SimpleNamespace(assert_target_unchanged=lambda *a:None)}
    for name,value in (packages|modules).items():monkeypatch.setitem(sys.modules,name,value)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    path=Path(__file__).resolve().parents[1]/'scripts/sparse_variability_worker.py'
    module_spec=importlib.util.spec_from_file_location('teacher_controls_test',path);worker=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(worker)
    cfg=dict(shape={'vocab_size':32},sampling={'temperature':.6,'top_k':20,'top_p':.95},overlay_files={},overlay_path=str(tmp_path),
        marlin_proof_files={},model='fake',mem_fraction=.85,budget=.05,min_budget=128,draft_manifest='fake')
    plan=dict(controls=controls,source_records=records,fingerprint='unit',scope='diagnostic',
        native_plan=dict(config=cfg,source_hashes={},units=[dict(arm='bf16_full',k=8,reserve_bytes=1)]))
    worker.teacher(plan,tmp_path)
    result=json.loads((tmp_path/'result.json').read_text())
    assert result['status']=='DIAGNOSTIC_COMPLETE' and len(result['comparisons'])==18 and physical.num_free_pages==512
    for probe in PROBES:
        repeat=next(r for r in result['comparisons'] if r['key']==probe+'_repeat1')
        assert repeat['raw_bitwise_equal'] and repeat['shared_prefix_kv']['bitwise_equal']
        dense=json.loads((tmp_path/(probe+'_dense9')/'result.json').read_text())
        assert dense['actual_final_query_rows']==72 and dense['execution'][-1]['phase']==0
        phase=json.loads((tmp_path/(probe+'_phase1')/'result.json').read_text())
        assert phase['actual_final_query_rows']==8 and phase['execution'][-1]['phase']==1


def test_selection_control_uses_actual_wrapper_output_abi_and_separate_hashes(tmp_path,monkeypatch):
    import ast,importlib.util,json,math,sys,types
    from pathlib import Path
    import torch
    root=Path(__file__).resolve().parents[1]
    source=(root/'third_party/SparseSpec/serve/attention/backend.py').read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='BatchTopKWrapper')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    ns=dict(torch=torch,math=math);exec('from __future__ import annotations\n'+ast.get_source_segment(source,node),ns)
    counter=[0]
    class Wrapper:
        run=ns['run']
        def __init__(self,**kw):
            self.MAX_TOTAL_VERIFY_KV_LEN=kw['MAX_TOTAL_VERIFY_KV_LEN'];self.MAX_DRAFT_KV_LEN=kw['MAX_DRAFT_KV_LEN']
            self.float_workspace_buffer=None;self._cached_module=types.SimpleNamespace(batch_topk=self.kernel)
        def kernel(self,values,indices,vs,starts,lens,ks,n,out_val,out_idx,buffer):
            counter[0]+=1
            for i in range(n):
                k=int(ks[i]);length=int(lens[i]);start=int(starts[i]);vstart=int(vs[i])
                positions=values[:,vstart:vstart+length].topk(k,dim=-1).indices
                chosen=indices[start+positions]
                if counter[0]%2:chosen=chosen.flip(-1)
                out_idx[i,:,:k]=chosen;out_val[i,:,:k]=1
    for name in ('empty','tensor','arange'):
        original=getattr(torch,name)
        def cpu(*a,_original=original,**kw):
            if kw.get('device')=='cuda':kw['device']='cpu'
            return _original(*a,**kw)
        monkeypatch.setattr(torch,name,cpu)
    class Event:
        def __init__(self,**kw):pass
        def record(self):pass
        def elapsed_time(self,other):return 1.
    monkeypatch.setattr(torch.cuda,'Event',Event)
    packages={name:types.ModuleType(name) for name in ('serve','serve.attention')}
    for m in packages.values():m.__path__=[]
    for name,value in (packages|{'serve.attention.backend':types.SimpleNamespace(BatchTopKWrapper=Wrapper)}).items():monkeypatch.setitem(sys.modules,name,value)
    spec=importlib.util.spec_from_file_location('selection_worker_test',root/'scripts/sparse_variability_worker.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    plan=dict(layers=2,kv_heads=2,lengths=[5,9],score_extent=64,selected_extent=16,repeats=2,
        cases=['distinct','cutoff_ties','all_equal','copy_all'],fingerprint='test')
    worker.selection(plan,tmp_path);result=json.loads((tmp_path/'result.json').read_text())
    assert len(result['cases'])==4 and not result['model_weights_loaded']
    assert all(c['ordered_variants']==2 and c['set_variants']==1 and c['all_membership_valid'] for c in result['cases'])
