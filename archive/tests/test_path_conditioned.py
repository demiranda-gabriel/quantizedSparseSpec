"""Held live KV diagnostic: reconstruction, real native metadata, startup and stopping."""
import array,json,sys,types
from pathlib import Path
import numpy as np
import pytest
import torch
from qspec_archive.path_state import Budget,KVJournal,StorageLimit,reconstruct,validate_refs
from qspec_archive.path_conditioned import LiveDiagnostic,strata,instrumented_step


def test_exact_delta_journal_handles_changed_old_rows_rollback_and_regrowth(tmp_path):
    budget=Budget(tmp_path,64*1024**2);journal=KVJournal(tmp_path/'kv_journal',budget,20)
    a=np.arange(7*16,dtype=np.uint16).reshape(7,2,2,1,2,2)
    states=[a.copy(),a[:4].copy(),np.concatenate([a,a[:2]])]
    states[1][1,0,0,0,0,0]=65535;states[2][0]=123
    refs=[]
    for i,state in enumerate(states):refs.append(journal.put('request',state,tmp_path/f'case{i}','row0'))
    journal.close();assert not list((tmp_path/'kv_journal/_working').glob('*'))
    for i,ref in enumerate(refs):assert np.array_equal(reconstruct(ref,tmp_path/f'restored{i}.npy'),states[i])
    validate_refs(refs)
    manifest=json.loads(Path(refs[-1]['path']).read_text());Path(manifest['parts'][0]['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='patch'):reconstruct(refs[-1],tmp_path/'bad.npy')


def test_budget_reserves_before_evidence_write(tmp_path):
    budget=Budget(tmp_path,9*1024**2)
    with pytest.raises(StorageLimit,match='INCOMPLETE'):budget.npz(tmp_path/'too_big.npz',values=np.zeros(2*1024**2,np.uint8))
    assert not (tmp_path/'too_big.npz').exists()


@pytest.mark.parametrize('different_single',[False,True])
def test_live_real_native_metadata_under_meta_default_preserves_all_actual_state(tmp_path,monkeypatch,different_single):
    exercise_live(tmp_path,monkeypatch,different_single)


@pytest.mark.parametrize('poison',['prefix','snapshot'])
def test_comparison_side_effects_block_evidence_commit(tmp_path,monkeypatch,poison):
    with pytest.raises(ValueError,match='Held actual KV|attention-score snapshot'):
        exercise_live(tmp_path,monkeypatch,False,poison)
    assert not list((tmp_path/'cases').glob('*/result.json'))


def exercise_live(tmp_path,monkeypatch,different_single,poison=None):
    from test_pillar_controls import native_harness
    from test_real_native import Role
    from qspec.spec import warp_probs
    model,pool=native_harness(monkeypatch)
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from serve.scheduler.spec_scheduler import SpecScheduler
    pool._physical_mem_cpu=torch.empty((2*pool.capacity,2,2,1,2,2),dtype=torch.bfloat16,device='cpu');pool._free_cpu=range(2*pool.capacity)
    model.target.model.config=types.SimpleNamespace(vocab_size=32)
    original=model
    class SingleChanged:
        def __getattr__(self,n):return getattr(original,n)
        def __setattr__(self,n,v):setattr(original,n,v)
        def __call__(self,**kw):
            raw=original(**kw)
            if different_single and len(kw['token_ids'])==8:raw[:,0]+=2
            if original.calls==3 and poison=='prefix':pool._physical_mem_gpu[:,int(group[0].kv_cache_ptr.indices[0])]=123
            if original.calls==3 and poison=='snapshot':snapshot['dump_logits'][0,0,0]=123
            return raw
    model=SingleChanged();group=[]
    for i in range(8):
        r=Request([1+i]*(4+i),100);r.attach_kv_pool(pool);r.real_entry={'observation_id':f'obs{i}'};group.append(r)
    scheduler=SpecScheduler(pool,model,chunk_size=32);scheduler.active_requests=group
    metadata,inputs=scheduler.prepare_forward_inputs();model.set_request_roles([r.status for r in group]);model.register_input(**inputs);model(**inputs)
    for r in group:
        r.token_ids.extend([2,3,4,5,6,7,8,9,10]);r.kv_cache_ptr,_=PillarCachePtr.from_kv_cache(r.kv_cache_ptr)
        r.kv_cache_ptr.allocate_tokens(8);r.status=Role.VERIFY;r.initial_idx=0;r.len_draft_probs=8
    metadata,inputs=scheduler.prepare_forward_inputs();model.set_request_roles([r.status for r in group]);model.register_input(**inputs);raw=model(**inputs)
    snapshot=pool.output_snapshot(metadata);metadata.update(snapshot)
    for r in group:r.status=Role.STALL
    warp=dict(temperature=.6,top_k=20,top_p=.95);p=warp_probs(raw,**warp);phase=pool.phase;pool.step()
    engine=types.SimpleNamespace(_diag_inputs=(metadata,inputs),kv_pool=pool,scheduler=scheduler,batch=8,k=8,model=model,
        _diag_raw=raw.clone(),_diag_phase=phase,last_probs=p,last_metadata=metadata,workload={'sampling':warp},args={})
    plan=dict(fingerprint='held-test',strata=dict(cuts=[],quotas=[1]),storage_bytes=64*1024**2,state_capacity=128,arm='bf16_sparse',scope='diagnostic',storage='bounded')
    diagnostic=LiveDiagnostic(plan,tmp_path,0);state=pool._physical_mem_gpu.clone();tokens=[list(r.token_ids) for r in group];saved_phase=pool.phase
    dtype=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device('meta'):diagnostic.check(engine)
    finally:torch.set_default_dtype(dtype);diagnostic.close()
    assert diagnostic.complete and torch.equal(state,pool._physical_mem_gpu) and saved_phase==pool.phase
    assert [list(r.token_ids) for r in group]==tokens and all(r.status==Role.STALL for r in group)
    case=diagnostic.cases[0];assert case['pending_snapshot_bitwise_equal'] and case['full_KV_before_after_bitwise_equal']
    assert len(case['rows'])==144 and all(r['bitwise_equal'] for r in case['rows'] if r['comparison']=='normal_matched')
    assert all(r['bitwise_equal'] for r in case['rows']) if not different_single else any(not r['bitwise_equal'] for r in case['rows'])
    for i,(r,ref) in enumerate(zip(group,case['kv_states'])):
        actual=state[:,list(r.kv_cache_ptr.indices)].transpose(0,1).contiguous().view(torch.uint16).numpy()
        assert np.array_equal(reconstruct(ref,tmp_path/f'check{i}.npy'),actual)
    with np.load(tmp_path/'cases/case00000/raw_bfloat16_bits.npz') as a:
        assert a['verify'].shape==(72,32)
        if different_single:assert a['normal_single'].shape==(72,32)
    from scripts.diagnose_path_conditioned import summarize
    pending=summarize(plan,tmp_path);assert not pending['complete'] and pending['unsealed_attempts']==[0]
    (tmp_path/'attempt0_target_audit.json').write_text(json.dumps(dict(fingerprint=plan['fingerprint'],target_weights_unchanged=True)))
    report=summarize(plan,tmp_path);assert report['complete'] and report['gate_verdict'] is None and report['actual_size']['journal_bytes']>0
    (tmp_path/'FAILED.json').write_text(json.dumps(dict(data_status='INCOMPLETE',reason='storage_budget')))
    assert summarize(plan,tmp_path)['status']=='INCOMPLETE'
    assert not (tmp_path/'DONE').exists()
    resumed=LiveDiagnostic(plan,tmp_path,1);assert resumed.complete;resumed.close()


@pytest.mark.parametrize('arm,mode',[('bf16_sparse','bf16_control'),('w4_sparse','w4')])
def test_both_live_startups_use_real_resource_validator(tmp_path,monkeypatch,arm,mode):
    import qspec.w4_draft as draft
    import qspec.w4_manifest_versions as versions
    import qspec_archive.path_conditioned as diagnostic
    from test_w4_draft import tiny_config
    from scripts import path_conditioned_worker as worker
    class Validated(Exception):pass
    native=types.ModuleType('serve.run');seen={}
    monkeypatch.setattr(draft,'load_manifest',lambda *a:types.SimpleNamespace(packed_bytes=128))
    monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    monkeypatch.setattr(diagnostic,'LiveDiagnostic',lambda *a:types.SimpleNamespace(close=lambda:None,cases=[]))
    def inference(*a,**kw):
        resource=draft.reserve_w4_resources(kw['draft_weight_manifest'],tiny_config(),kw['max_batch_size'],kw['spec_stride'],kw['draft_weight_mode'],kw['draft_reserve_bytes'])
        seen.update(mode=resource.mode,cache=kw['kv_cache'],chunk=kw['chunk_size'],async_cpu=kw['async_cpu']);raise Validated()
    native.run_inference=inference;packages={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for m in packages.values():m.__path__=[]
    packages['serve'].run=native;packages['serve.model'].w4_draft=draft
    for n,m in (packages|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    workload=tmp_path/'workload.json';workload.write_text(json.dumps(dict(sampling={'max_new_tokens':16})))
    cfg=dict(workload_path=str(workload),diagnostic_cap=None,prefill_query_cap=256,model='fake',mem_fraction=.85,shape={'max_position_embeddings':40960},budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    with pytest.raises(Validated):worker.run(dict(native_plan=dict(config=cfg),source_result=dict(unit=dict(batch=8,k=8,reserve_bytes=4*1024**3)),arm=arm),tmp_path,0,100)
    assert seen==dict(mode=mode,cache='pillar',chunk=32,async_cpu=True)


def test_incomplete_storage_status_is_not_relabelled_paused(tmp_path):
    from scripts.diagnose_path_conditioned import summarize
    plan=dict(fingerprint='p',strata={'quotas':[200]},arm='w4_sparse',scope='diagnostic',storage='64GiB')
    (tmp_path/'FAILED.json').write_text(json.dumps(dict(data_status='INCOMPLETE',reason='storage_budget')))
    report=summarize(plan,tmp_path);assert report['status']=='INCOMPLETE' and not report['complete'] and report['gate_verdict'] is None
    assert not (tmp_path/'DONE').exists()


def test_context_strata_and_private_capture_refuse_unmatched_source():
    spec=strata([dict(phase='verify',contexts=[i+8]*8) for i in range(400)],8,200)
    assert spec['quotas']==[50]*4 and len(spec['cuts'])==3
    with pytest.raises(ValueError,match='fewer'):strata([],8,200)
    with pytest.raises(ValueError,match='adapter'):instrumented_step(test_context_strata_and_private_capture_refuse_unmatched_source)
