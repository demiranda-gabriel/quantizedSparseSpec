"""Early peak projection includes late contexts; no diagnostic math changes."""
import json,types
from pathlib import Path
import pytest
from qspec_archive.path_storage_projection import projection,check_projection,PROJECTION_POLICY,ProjectedDiagnostic,GIB
from qspec_archive.path_state import StorageLimit


def plan(tmp_path):
    w=tmp_path/'workload.json';w.write_text(json.dumps(dict(entries=[dict(prompt_token_ids=[1]*100) for _ in range(60)],sampling={'max_new_tokens':4096})))
    return dict(fingerprint='projection',storage_bytes=100*GIB,state_capacity=4202,KV_bytes_per_token=147456,projection=dict(PROJECTION_POLICY),coverage=dict(special_observations=list(range(20))),
        native_plan=dict(config=dict(workload_path=str(w),diagnostic_cap=4096,shape=dict(vocab_size=151936))),source_result=dict(unit=dict(batch=8,k=4)))


def row(raw=1,journal=1):return dict(raw_aliases={'normal_matched':'verify'},_projection_raw_bytes=raw,_projection_journal_bytes=journal,_projection_other_bytes=0)


def test_projection_includes_full_late_cap_even_when_first40_tiny(tmp_path):
    p=plan(tmp_path);r=projection(p,[row() for _ in range(40)])
    assert not r['early_stop'] and r['components']['uncompressed_corpus']==60*(100+4096+4+2)*147456
    assert r['projected_peak_bytes']>70*GIB and r['components']['peak_live_scratch']>4*GIB
    assert r['components']['filler_allowance']>8*GIB and r['components']['resume_allowance']>8*GIB


def test_projection_stops_at40_with_separate_persisted_reason(tmp_path):
    p=plan(tmp_path)
    assert check_projection(p,tmp_path,annotated=[row() for _ in range(39)]) is None
    with pytest.raises(StorageLimit,match='Storage projection at40cases'):
        check_projection(p,tmp_path,annotated=[row(journal=GIB) for _ in range(40)])
    report=json.loads((tmp_path/'storage_projection.json').read_text())
    assert report['early_stop'] and report['projected_peak_bytes']>100*GIB and report['fingerprint']=='projection'


def test_projection_checks_case40_and80_once_and_on_resumed_attempt(tmp_path,monkeypatch):
    import qspec_archive.path_conditioned_v2 as prior
    import qspec_archive.path_storage_projection as m
    calls=[]
    monkeypatch.setattr(prior.CoverageDiagnostic,'persist',lambda self:None)
    monkeypatch.setattr(m,'annotated_cases',lambda out,cases,start=0:cases[start:])
    monkeypatch.setattr(m,'check_projection',lambda p,out,attempt,annotated:calls.append((attempt,len(annotated))))
    d=object.__new__(ProjectedDiagnostic);d.plan=plan(tmp_path);d.out=tmp_path;d.attempt=0;d.projection_block=-1;d.projection_rows=[]
    for n in (39,40,40,41,79,80,80):d.cases=[row() for _ in range(n)];d.persist()
    assert calls==[(0,40),(0,80)]
    d.attempt=1;d.projection_block=-1;d.projection_rows=[];d.persist();assert calls[-1]==(1,80)


def test_new_planner_authorizes100_all_only_and_preserves_old_plan(tmp_path,monkeypatch):
    import scripts.diagnose_path_conditioned_v2 as old
    from scripts import diagnose_path_conditioned_v3 as new
    import copy
    base=plan(tmp_path);base.update(fingerprint='old64',storage_bytes=64*GIB,source_hashes={},input_hashes={})
    base['native_plan']['config']['shape']['num_hidden_layers']=36
    monkeypatch.setattr(old,'make_plan',lambda *a:copy.deepcopy(base))
    current=new.make_plan(tmp_path,'w4_sparse','all')
    assert current['storage_bytes']==100*GIB and base['storage_bytes']==64*GIB
    assert current['projection']['first_cases']==40 and current['fingerprint']!='old64'
    with pytest.raises(ValueError,match='journal all'):new.make_plan(tmp_path,'w4_sparse','inequality-plus-10pct')


def test_v3_worker_real_loader_boundary_and_projection_sealed_incomplete(tmp_path,monkeypatch):
    # Reuse the full v2 deadline harness against the new worker entry point.
    from scripts import path_conditioned_v3_worker as worker
    import qspec_archive.path_storage_projection as p
    import qspec_archive.path_conditioned_v2 as original
    import qspec.real_modes as modes
    import qspec.w4_draft as draft
    import qspec.w4_manifest_versions as versions
    import sys
    from qspec.sparsespec_check import fingerprint
    monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    monkeypatch.setattr(p,'ProjectedDiagnostic',lambda *a:types.SimpleNamespace(close=lambda:None,cases=[],complete=False,coverage=types.SimpleNamespace(retired={})))
    monkeypatch.setattr(original,'instrumented_step',lambda x:x)
    import qspec_archive.path_conditioned as capture
    monkeypatch.setattr(capture,'instrumented_step',lambda x:x)
    class Engine:
        def __init__(self,model,pool,workload,*a,**kw):self.workload=workload
        def step(self,*a):pass
        def run(self):raise StorageLimit('Storage projection at40cases: peak999>100; diagnostic INCOMPLETE')
    monkeypatch.setattr(modes,'ModeEngine',Engine)
    seals=[];monkeypatch.setattr(draft,'assert_target_unchanged',lambda *a:seals.append(True))
    native=types.ModuleType('serve.run');pk={n:types.ModuleType(n) for n in ('serve','serve.model')}
    for v in pk.values():v.__path__=[]
    pk['serve'].run=native;pk['serve.model'].w4_draft=draft
    for n,v in (pk|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,v)
    def infer(*a,**kw):
        model=types.SimpleNamespace(target=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[])),draft=types.SimpleNamespace(model=types.SimpleNamespace(modules=lambda:[])),target_weight_snapshot={'parameters':{}})
        native.run_spec_scheduler(model,types.SimpleNamespace(kv_cache_class=type('PillarCachePtr',(),{})),[],spec_stride=4)
    native.run_inference=infer
    from test_path_conditioned_v2 import records
    from qspec_archive.path_coverage import coverage_spec
    w=tmp_path/'w.json';w.write_text(json.dumps(dict(entries=[r['entry'] for r in records()],sampling={'max_new_tokens':4096})))
    cfg=dict(workload_path=str(w),diagnostic_cap=4096,model='fake',mem_fraction=.85,shape=dict(num_hidden_layers=36,max_position_embeddings=131072),budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    # BF16 draft permits a tiny module stub; actual loader validators are covered separately.
    pl=dict(fingerprint='seal',arm='bf16_sparse',coverage=coverage_spec(records()),scope='diagnostic',storage='100GiB',native_plan=dict(config=cfg),source_result=dict(unit=dict(k=4,reserve_bytes=4*GIB),target_weight_content_fingerprint=fingerprint({})))
    worker.run(pl,tmp_path,0,300)
    assert seals==[True] and (tmp_path/'attempt0_target_audit.json').exists()
    failed=json.loads((tmp_path/'FAILED.json').read_text());report=json.loads((tmp_path/'result.json').read_text())
    assert failed['reason']=='storage_projection' and report['status']=='INCOMPLETE' and report['gate_verdict'] is None and not (tmp_path/'DONE').exists()


@pytest.mark.parametrize('arm,mode',[('bf16_sparse','bf16_control'),('w4_sparse','w4')])
def test_v3_real_resource_validator_modes(tmp_path,monkeypatch,arm,mode):
    import qspec.w4_draft as draft
    import qspec.w4_manifest_versions as versions
    import qspec_archive.path_storage_projection as diagnostics
    from scripts import path_conditioned_v3_worker as worker
    from test_w4_draft import tiny_config
    import sys
    class Validated(Exception):pass
    monkeypatch.setattr(versions,'install_versioned_loader',lambda m:None)
    monkeypatch.setattr(draft,'load_manifest',lambda *a:types.SimpleNamespace(packed_bytes=128))
    monkeypatch.setattr(diagnostics,'ProjectedDiagnostic',lambda *a:types.SimpleNamespace(close=lambda:None,cases=[],coverage=types.SimpleNamespace(retired={})))
    native=types.ModuleType('serve.run');pk={n:types.ModuleType(n) for n in ('serve','serve.model')};seen={}
    for m in pk.values():m.__path__=[]
    pk['serve'].run=native;pk['serve.model'].w4_draft=draft
    for n,m in (pk|{'serve.run':native,'serve.model.w4_draft':draft}).items():monkeypatch.setitem(sys.modules,n,m)
    def infer(*a,**kw):
        b=draft.reserve_w4_resources(kw['draft_weight_manifest'],tiny_config(),kw['max_batch_size'],kw['spec_stride'],kw['draft_weight_mode'],kw['draft_reserve_bytes']);seen.update(mode=b.mode,k=b.stride);raise Validated()
    native.run_inference=infer
    w=tmp_path/'w.json';w.write_text(json.dumps(dict(sampling={'max_new_tokens':4096})))
    cfg=dict(workload_path=str(w),diagnostic_cap=4096,model='fake',mem_fraction=.85,shape=dict(max_position_embeddings=131072),budget=.05,min_budget=128,sampling={'temperature':.6},draft_manifest='fake')
    with pytest.raises(Validated):worker.run(dict(native_plan=dict(config=cfg),source_result=dict(unit=dict(k=4,reserve_bytes=4*GIB)),arm=arm),tmp_path,0,300)
    assert seen==dict(mode=mode,k=4)
