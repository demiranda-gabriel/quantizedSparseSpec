"""Frozen policy, complete source paths, canonical padded teacher and real loader boundary."""
import array,importlib.util,json,sys,types
from pathlib import Path
import numpy as np
import pytest
import torch
from qspec_archive.native_gate2 import POLICY,POLICY_FP,check_policy,source_paths,block_specs,sparse_distance
from qspec_archive.native_gate2_reference import run_blocks
from qspec.real_trace import save_trace
from test_pillar_controls import native_harness,ROOT
from test_real_native import native_methods


def test_policy_bounds_and_path_sensitivity_are_frozen():
    check_policy(dict(policy=POLICY,policy_fingerprint=POLICY_FP))
    with pytest.raises(ValueError):check_policy(dict(policy=dict(POLICY,total_variation=.1),policy_fingerprint=POLICY_FP))
    assert sparse_distance((np.array([5]),np.array([1.])),(np.array([5]),np.array([1.])))['passed']
    assert not sparse_distance((np.array([5]),np.array([1.])),(np.array([6]),np.array([1.])))['passed']


@pytest.mark.parametrize('sparse',[False,True])
def test_source_mapping_tracks_generation_not_async_collection(sparse):
    entries=[dict(observation_id=str(i),prompt_token_ids=[1,2]) for i in range(2)]
    records=[dict(entry=dict(e,slot=i),output_ids=[5,6,7],finish_reason='cap') for i,e in enumerate(entries)]
    rows=[dict(phase='prefill',batch=2,contexts=[0,0])];rounds=[]
    if sparse:
        rows += [dict(phase=p,batch=2,contexts=[n,n]) for p,n in [('draft',2),('draft',3),('verify',4),('stall',5)]]
        rounds=[dict(observation_id=str(i),before_output=1,after_output=3,appended=2,kv_before=5,kv_after=4) for i in range(2)]
    else:rows += [dict(phase='normal',batch=2,contexts=[n,n]) for n in (2,3,4)]
    paths=source_paths(records,rows,rounds,entries,dict(batch=2,k=2,mode='pillar' if sparse else 'full'),dict(prefill_query_cap=64))
    for i in ('0','1'):
        assert [r['iteration'] for r in paths['paths'][i]]==([0,3,3] if sparse else [0,1,2])
        assert paths['paths'][i][0]['M']==4 and all(r['M']==(6 if sparse else 2) for r in paths['paths'][i][1:])
    rows[-1]['contexts']=[999,999]
    with pytest.raises(ValueError,match='context'):source_paths(records,rows,rounds,entries,dict(batch=2,k=2,mode='pillar' if sparse else 'full'),dict(prefill_query_cap=64))


def test_canonical_reference_full_coverage_padding_phase_resume_meta_default(tmp_path,monkeypatch):
    model,pool=native_harness(monkeypatch)
    class Scheduler:
        prepare_forward_inputs=native_methods()['prepare_forward_inputs']
        def __init__(self,p,m,**kw):self.model=m;self._args=kw;self.async_on=False
    monkeypatch.setitem(sys.modules,'serve.scheduler.scheduler',types.SimpleNamespace(BaseScheduler=Scheduler))
    original=model
    class CanonicalModel:
        def __getattr__(self,name):return getattr(original,name)
        def __call__(self,**kw):
            kw=dict(kw,all_kv_indptr=kw['kv_indptr'],all_kv_len_arr=kw['kv_len_arr'])
            out=original(**kw);out.fill_(-80);out[:,5]=80;return out
    model=CanonicalModel();records=[]
    for i in range(9):
        ids=[5]*(1+i%4);path=tmp_path/f'source{i}.npz'
        supports=[(np.array([5],np.int32),np.array([1.],np.float32)) for _ in ids]
        if i==8:supports[0]=(np.array([5,6],np.int32),np.array([.5,.5],np.float32))
        save_trace(path,supports)
        records.append(dict(entry=dict(observation_id=f'{i:02d}',prompt_token_ids=[1]*(2+i)),output_ids=ids,target_support_file=str(path)))
    blocks=block_specs(records);assert [b['real'] for b in blocks]==[8,1]
    assert blocks[1]['start_phase']==(blocks[0]['expected_prefill_steps']+blocks[0]['decode_steps'])%2
    payload=dict(records=records,blocks=blocks,source_paths=dict(paths={r['entry']['observation_id']:[dict(executor='graph',bank=72,M=72)]*len(r['output_ids']) for r in records}))
    file=tmp_path/'payload.json';file.write_text(json.dumps(payload))
    unit=dict(payload=str(file),source_result=dict(role_graph_banks=dict(target=[8,72,256])))
    plan=dict(fingerprint='cpu',native_plan=dict(config=dict(sampling={'temperature':.6,'top_k':20,'top_p':.95},shape={'vocab_size':32})))
    out=tmp_path/'out';out.mkdir()
    with torch.device('meta'):reports,complete=run_blocks(plan,unit,out,model,pool,{},max_seconds=1000)
    assert complete and pool.num_free_pages==pool.capacity and sum(r['checked_tokens'] for r in reports)==sum(len(r['output_ids']) for r in records)
    assert sum(r['failed_tokens'] for r in reports)==1 and reports[-1]['status']=='FAIL'
    evidence=[json.loads(l) for l in (out/'block0001/rows.jsonl').read_text().splitlines()]
    assert len(evidence)==1 and evidence[0]['reference_path']['M']==8 and evidence[0]['source_path']['M']==72
    before=original.calls;run_blocks(plan,unit,out,model,pool,{},max_seconds=1000);assert original.calls==before
    small=tmp_path/'paused';small.mkdir();rs,complete=run_blocks(plan,unit,small,model,pool,{},max_seconds=0)
    assert not complete and not rs and original.calls==before


def test_mandatory_failed_full_baseline_blocks_gate_and_keeps_hf(tmp_path):
    from scripts.check_native_preservation import summarize
    units=[]
    for name in ('b8_bf16_full','b8_bf16_sparse','b8_w4_sparse'):
        units.append(dict(name=name,expected_tokens=10,hf_report=dict(status='FAIL',checked_tokens=10),hf_report_path='retained_hf'))
        folder=tmp_path/name;folder.mkdir()
        (folder/'result.json').write_text(json.dumps(dict(unit=name,fingerprint='unit',checked_tokens=10,status='FAIL' if name.endswith('_full') else 'PASS')))
    result=summarize(dict(units=units,fingerprint='unit',scope='same-engine preservation'),tmp_path)
    assert result['status']=='FAIL' and result['full_baseline_status']=='FAIL' and (tmp_path/'DONE').exists()
    assert all(r['status']=='FAIL' for r in result['hf_gate'].values())


def test_reference_startup_uses_real_supported_full_loader_mode(tmp_path,monkeypatch):
    import qspec.w4_draft as draft
    from test_w4_draft import tiny_config
    from scripts import native_preservation_worker as worker
    import qspec.w4_manifest_versions as versions
    class Validated(Exception):pass
    native=types.ModuleType('serve.run');seen={}
    monkeypatch.setattr(draft,'load_manifest',lambda *a:types.SimpleNamespace(packed_bytes=128))
    monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    def inference(*a,**kw):
        b=draft.reserve_w4_resources(kw['draft_weight_manifest'],tiny_config(),kw['max_batch_size'],kw['spec_stride'],kw['draft_weight_mode'],kw['draft_reserve_bytes'])
        seen.update(mode=b.mode,cache=kw['kv_cache'],chunk=kw['chunk_size']);raise Validated()
    native.run_inference=inference
    packages={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for m in packages.values():m.__path__=[]
    packages['serve'].run=native;packages['serve.model'].w4_draft=draft
    for n,m in (packages|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    cfg=dict(model='fake',mem_fraction=.85,shape={'max_position_embeddings':40960},budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    unit=dict(source_result=dict(unit=dict(k=8,reserve_bytes=4*1024**3)))
    with pytest.raises(Validated):worker.run(dict(native_plan=dict(config=cfg)),unit,tmp_path,100)
    assert seen==dict(mode='bf16_full',cache='full',chunk=32)
