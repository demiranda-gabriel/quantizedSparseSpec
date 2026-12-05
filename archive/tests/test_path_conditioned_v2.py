"""Coverage design, both native query geometries/phases, and intervention sentinels."""
import json,types,sys
from pathlib import Path
import numpy as np
import pytest
import torch
from qspec_archive.path_coverage import Coverage,coverage_spec,CompactBudget,ActiveJournal,keep_state
from qspec_archive.path_conditioned_v2 import CoverageDiagnostic
from qspec_archive.path_state import reconstruct


def records():return [dict(entry=dict(observation_id=f'obs{i:02}',scored=True),output_ids=[1]*1000) for i in range(60)]


def test_full_sixty_focal_caps_context_spread_phase_balance_and_fillers():
    coverage=Coverage(coverage_spec(records()))
    for start in range(0,60,8):
        group=[types.SimpleNamespace(real_entry=dict(observation_id=f'obs{i:02}',scored=True),real_committed=[1]) for i in range(start,min(60,start+8))]
        group +=[types.SimpleNamespace(real_entry=dict(observation_id=f'filler-{i}',scored=False),real_committed=[1]) for i in range(8-len(group))]
        for n in range(1,1101):
            for r in group:r.real_committed=[1]*n
            selected=coverage.choose(group)
            if selected:coverage.cases.append(dict(coverage=selected))
        for r in group:
            if r.real_entry['scored']:coverage.retired[r.real_entry['observation_id']]={}
    assert coverage.complete
    counts,fill,phases,controls=coverage.counts()
    assert set(counts.values())=={6} and fill>=40 and abs(phases[0]-phases[1])<=1 and controls==20
    assert len(coverage.cases) in (400,401)
    for ident in counts:
        stages=[c['coverage']['committed_outputs'] for c in coverage.cases if c['coverage']['observation_id']==ident]
        assert stages==sorted(stages) and stages[-1]>=900


def test_missing_live_milestones_are_exposed_and_focal_counts_are_separate():
    spec=coverage_spec(records());coverage=Coverage(spec)
    for ident in spec['targets']:
        coverage.cases.append(dict(coverage=dict(observation_id=ident,kind='scored',assigned_phase=len(coverage.cases)%2,controls=ident in spec['special_observations'])))
        coverage.retired[ident]=dict(finish='eos',outputs=50)
    for i in range(40):coverage.cases.append(dict(coverage=dict(observation_id=f'filler-{i}',kind='filler',assigned_phase=i%2,controls=False)))
    assert coverage.complete and coverage.report()['actual_steps']==100
    assert len(coverage.report()['unreached_milestones'])==60
    assert coverage.report()['scored_observations_covered']==60


def test_lossless_compression_retired_scratch_and_seeded_policy(tmp_path):
    budget=CompactBudget(tmp_path,64*1024**2);journal=ActiveJournal(tmp_path/'kv_journal',budget,100)
    bits=np.arange(20*16,dtype=np.uint16).reshape(20,2,2,1,2,2)
    ref=journal.put('live',bits,tmp_path,'row0');before=budget.used;journal.forget('live')
    assert budget.used<before and np.array_equal(reconstruct(ref,tmp_path/'restored.npy'),bits)
    assert keep_state('inequality-plus-10pct','same',[dict(comparison='normal_single',bitwise_equal=False,raw_bitwise_equal=False)])
    flags=[keep_state('inequality-plus-10pct',str(i),[dict(comparison='normal_single',bitwise_equal=True,raw_bitwise_equal=False)]) for i in range(1000)]
    assert 60<sum(flags)<140
    assert flags==[keep_state('inequality-plus-10pct',str(i),[dict(comparison='normal_single',bitwise_equal=True,raw_bitwise_equal=False)]) for i in range(1000)]


@pytest.mark.parametrize('k,phase',[(8,0),(8,1),(4,0),(4,1)])
@pytest.mark.parametrize('poison',[None,'future','repeat'])
def test_native_meta_default_interventions_preserve_actual_state(tmp_path,monkeypatch,k,phase,poison):
    from test_pillar_controls import native_harness
    from test_real_native import Role
    from qspec.spec import warp_probs
    model,pool=native_harness(monkeypatch)
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from serve.scheduler.spec_scheduler import SpecScheduler
    original_init=SpecScheduler.__init__
    def init(self,*a,**kw):original_init(self,*a,**kw);self.spec_stride=k
    monkeypatch.setattr(SpecScheduler,'__init__',init)
    Q=k+1;model.target.captured_bsz=np.array([8,8*Q,256]);model.target.model.config=types.SimpleNamespace(vocab_size=32)
    pool._physical_mem_cpu=torch.empty((2*pool.capacity,2,2,1,2,2),dtype=torch.bfloat16,device='cpu');pool._free_cpu=range(2*pool.capacity)
    original=model
    class Model:
        single_calls=0
        def __getattr__(self,n):return getattr(original,n)
        def __setattr__(self,n,v):
            if n=='single_calls':object.__setattr__(self,n,v)
            else:setattr(original,n,v)
        def __call__(self,**kw):
            out=original(**kw)
            if len(kw['token_ids'])==8:
                self.single_calls+=1
                if poison=='repeat' and self.single_calls>Q:out[:,0]+=5
            if poison=='future' and len(kw['token_ids'])==8*Q and int(kw['token_ids'][-1])==Q+2:out[::Q,0]+=5
            return out
    model=Model();group=[]
    for i in range(8):
        r=Request([i+1]*(4+i),100);r.attach_kv_pool(pool);r.real_entry=dict(observation_id=f'obs{i:02}',scored=True);r.real_committed=[1];group.append(r)
    scheduler=SpecScheduler(pool,model,chunk_size=32);scheduler.active_requests=group
    _,inputs=scheduler.prepare_forward_inputs();model.set_request_roles([r.status for r in group]);model.register_input(**inputs);model(**inputs)
    for r in group:
        r.token_ids.extend(range(2,Q+2));r.kv_cache_ptr,_=PillarCachePtr.from_kv_cache(r.kv_cache_ptr);r.kv_cache_ptr.allocate_tokens(k)
        r.status=Role.VERIFY;r.initial_idx=0;r.len_draft_probs=k
    pool.phase_idx=phase;meta,inputs=scheduler.prepare_forward_inputs();model.set_request_roles([r.status for r in group]);model.register_input(**inputs);raw=model(**inputs)
    meta.update(pool.output_snapshot(meta));warp=dict(temperature=.6,top_k=20,top_p=.95);p=warp_probs(raw,**warp)
    for r in group:r.status=Role.STALL
    pool.step();engine=types.SimpleNamespace(_diag_inputs=(meta,inputs),kv_pool=pool,scheduler=scheduler,batch=8,k=k,model=model,_diag_raw=raw.clone(),_diag_phase=phase,last_probs=p,last_metadata=meta,workload={'sampling':warp},args={})
    plan=dict(fingerprint='v2test',coverage=coverage_spec(records()),journal_policy='all',storage_bytes=64*1024**2,state_capacity=128)
    diagnostic=CoverageDiagnostic(plan,tmp_path,0);diagnostic.selection=dict(observation_id='obs00',request=0,slot=0,kind='scored',assigned_phase=phase,controls=True)
    state=pool._physical_mem_gpu.clone();saved_phase=pool.phase;dtype=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device('meta'):diagnostic.check(engine)
    finally:torch.set_default_dtype(dtype);diagnostic.close()
    case=diagnostic.cases[0];assert torch.equal(state,pool._physical_mem_gpu) and saved_phase==pool.phase
    assert case['verify_path']['M']==8*Q and case['verify_path']['phase']==phase
    assert case['future_intervention']['protected_KV']['bitwise_equal']
    with np.load(tmp_path/'cases/case00000/future_protected_KV_bits.npz') as saved:
        assert saved['actual'].dtype==np.uint16 and np.array_equal(saved['actual'],saved['reference'])
    for kind in ('normal_matched','normal_single','normal_single_repeat','future_verify'):
        rr=[r for r in case['rows'] if r['comparison']==kind]
        assert len(rr)==8*(Q//2 if kind=='future_verify' else Q)
        if (kind,poison) in [('normal_single_repeat','repeat'),('future_verify','future')]:assert any(not r['raw_bitwise_equal'] for r in rr)
        else:assert all(r['bitwise_equal'] and r['raw_bitwise_equal'] for r in rr)
    assert 'normal_single_repeat' in case['normal_paths'] and case['normal_paths']['future_verify'][0]['role']=='VERIFY'
    ref=case['kv_states'][0];assert np.array_equal(reconstruct(ref,tmp_path/'restored.npy'),state[:,list(group[0].kv_cache_ptr.indices)].transpose(0,1).contiguous().view(torch.uint16).numpy())
    assert case['coverage']['kind']=='scored' and case['journal_retained']


@pytest.mark.parametrize('arm,mode,k',[('bf16_sparse','bf16_control',8),('w4_sparse','w4',8),('bf16_sparse','bf16_control',4),('w4_sparse','w4',4)])
def test_v2_real_loader_modes(tmp_path,monkeypatch,arm,mode,k):
    import qspec.w4_draft as draft
    import qspec.w4_manifest_versions as versions
    import qspec_archive.path_conditioned_v2 as diagnostic
    from test_w4_draft import tiny_config
    from scripts import path_conditioned_v2_worker as worker
    class Validated(Exception):pass
    native=types.ModuleType('serve.run');seen={}
    monkeypatch.setattr(draft,'load_manifest',lambda *a:types.SimpleNamespace(packed_bytes=128));monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    monkeypatch.setattr(diagnostic,'CoverageDiagnostic',lambda *a:types.SimpleNamespace(close=lambda:None,cases=[],coverage=types.SimpleNamespace(retired={})))
    def inference(*a,**kw):
        b=draft.reserve_w4_resources(kw['draft_weight_manifest'],tiny_config(),kw['max_batch_size'],kw['spec_stride'],kw['draft_weight_mode'],kw['draft_reserve_bytes'])
        seen.update(mode=b.mode,k=b.stride,cache=kw['kv_cache']);raise Validated()
    native.run_inference=inference;packages={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for m in packages.values():m.__path__=[]
    packages['serve'].run=native;packages['serve.model'].w4_draft=draft
    for n,m in (packages|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    workload=tmp_path/'workload.json';workload.write_text(json.dumps(dict(sampling={'max_new_tokens':16})))
    cfg=dict(workload_path=str(workload),diagnostic_cap=None,model='fake',mem_fraction=.85,shape={'max_position_embeddings':40960},budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    with pytest.raises(Validated):worker.run(dict(native_plan=dict(config=cfg),source_result=dict(unit=dict(k=k,reserve_bytes=4*1024**3)),arm=arm),tmp_path,0,100)
    assert seen==dict(mode=mode,k=k,cache='pillar')


def test_resume_pool_skips_retired_and_continues_real_fillers(monkeypatch):
    from qspec_archive.path_coverage import CoveragePool,assign_phase
    entries=[dict(observation_id=f'obs{i:02}',source_seed=i,seed=i,prompt_token_ids=[1,2]) for i in range(60)]
    diagnostic=types.SimpleNamespace(coverage=types.SimpleNamespace(retired={e['observation_id']:{} for e in entries[:-1]}),complete=False)
    pool=CoveragePool(entries,diagnostic);entry=pool.fill(0);assert entry['observation_id']=='obs59' and entry['scored']
    pool.retire(0);diagnostic.coverage.retired['obs59']={}
    assert len(pool.completed)==60 and not pool.done
    filler=pool.fill(0);assert not filler['scored'] and filler['observation_id'].startswith('filler-')
    phase=types.SimpleNamespace(phase=0,phase_idx=0);selection={'assigned_phase':1};seen=[]
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:seen.append(phase.phase_idx))
    assign_phase(phase,selection)
    assert seen==[0] and phase.phase_idx==1 and selection['natural_phase_before_assignment']==0 and selection['synchronized_before_phase_assignment']


def test_completed_cases_and_retirements_require_seals_and_keep_no_verdict(tmp_path):
    from scripts.diagnose_path_conditioned_v2 import summarize
    spec=coverage_spec(records());plan=dict(fingerprint='s',coverage=spec,arm='bf16_sparse',scope='diagnostic',storage='64GiB')
    cases=[]
    for i,ident in enumerate(spec['targets']):
        selection=dict(observation_id=ident,kind='scored',assigned_phase=i%2,controls=ident in spec['special_observations'],request=0)
        cases.append(dict(fingerprint='s',attempt=0,coverage=selection,rows=[],journal_retained=False,future_intervention={'protected_KV':{'bitwise_equal':True}} if selection['controls'] else None))
    for i in range(40):cases.append(dict(fingerprint='s',attempt=0,coverage=dict(observation_id=f'filler-{i}',kind='filler',assigned_phase=i%2,controls=False,request=0),rows=[],journal_retained=False,future_intervention=None))
    for i,c in enumerate(cases):
        d=tmp_path/'cases'/f'case{i:05d}';d.mkdir(parents=True);(d/'result.json').write_text(json.dumps(c))
    (tmp_path/'coverage.json').write_text(json.dumps(dict(fingerprint='s',retired={ident:dict(attempt=1) for ident in spec['targets']})))
    result=summarize(plan,tmp_path);assert not result['complete'] and result['unsealed_attempts']==[0,1] and result['gate_verdict'] is None
    for attempt in (0,1):(tmp_path/f'attempt{attempt}_target_audit.json').write_text(json.dumps(dict(fingerprint='s',target_weights_unchanged=True)))
    assert summarize(plan,tmp_path)['complete']
    (tmp_path/'FAILED.json').write_text(json.dumps(dict(data_status='INCOMPLETE',reason='storage_budget')))
    assert summarize(plan,tmp_path)['status']=='INCOMPLETE' and not (tmp_path/'DONE').exists()


def test_worker_model_setup_counts_toward_deadline_and_seals_pause(tmp_path,monkeypatch):
    from scripts import path_conditioned_v2_worker as worker
    import qspec.real_modes as modes
    import qspec_archive.path_conditioned_v2 as diagnostic
    import qspec.w4_draft as draft
    import qspec.w4_manifest_versions as versions
    from qspec.sparsespec_check import fingerprint
    clock=[0.];monkeypatch.setattr(worker.time,'perf_counter',lambda:clock[0])
    class Engine:
        def __init__(self,model,pool,workload,*args,**kw):self.workload=workload
        def step(self,*a):pass
        def run(self):self.deadline()
    monkeypatch.setattr(modes,'ModeEngine',Engine)
    monkeypatch.setattr(diagnostic,'instrumented_step',lambda original:original)
    monkeypatch.setattr(diagnostic,'CoverageDiagnostic',lambda *a:types.SimpleNamespace(close=lambda:None,cases=[],complete=False,coverage=types.SimpleNamespace(retired={})))
    monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    seals=[];monkeypatch.setattr(draft,'assert_target_unchanged',lambda *a:seals.append(True))
    native=types.ModuleType('serve.run');packages={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for m in packages.values():m.__path__=[]
    packages['serve'].run=native;packages['serve.model'].w4_draft=draft
    for n,m in (packages|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    def inference(*a,**kw):
        clock[0]=900.
        model=types.SimpleNamespace(target=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[])),draft=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[])),target_weight_snapshot={'parameters':{}})
        pool=types.SimpleNamespace(kv_cache_class=type('PillarCachePtr',(),{}))
        native.run_spec_scheduler(model,pool,[],spec_stride=8)
    native.run_inference=inference
    entries=[dict(observation_id=f'obs{i:02}') for i in range(60)];w=tmp_path/'workload.json';w.write_text(json.dumps(dict(entries=entries,sampling={'max_new_tokens':16})))
    cfg=dict(workload_path=str(w),diagnostic_cap=None,model='fake',mem_fraction=.85,shape=dict(max_position_embeddings=40960,num_hidden_layers=2),budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    plan=dict(fingerprint='deadline',coverage=coverage_spec(records()),arm='bf16_sparse',scope='diagnostic',storage='64GiB',native_plan=dict(config=cfg),source_result=dict(unit=dict(k=8,reserve_bytes=4*1024**3),target_weight_content_fingerprint=fingerprint({})))
    worker.run(plan,tmp_path,0,300)
    result=json.loads((tmp_path/'result.json').read_text())
    assert seals==[True] and (tmp_path/'PAUSED.json').exists() and (tmp_path/'attempt0_target_audit.json').exists()
    assert result['status']=='PAUSED' and not result['complete'] and result['gate_verdict'] is None
