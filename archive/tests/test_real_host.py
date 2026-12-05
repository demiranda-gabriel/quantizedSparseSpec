"""Host metadata ownership, exact original planner and NORMAL/EOS/drain replay."""
import array,ast,copy
from pathlib import Path
from types import MethodType,SimpleNamespace as NS
import numpy as np
import pytest
import torch
from qspec_archive.real_host import bounded_normal_tokens,host_triplet,plan_from_host_source,install_host_planner,HostEngine
from qspec.real_native_sampling import NativeRealSampler
from qspec.real_modes_sampling import ModeSampler
from qspec.real_profile import ComponentProfile
from test_real_native import full_engine


def test_bounded_collection_slices_only_new_tokens_in_large_history():
    class Tokens:
        def __init__(self):self.read=[]
        def __getitem__(self,key):
            self.read.append(key)
            if key==-1:return -233
            assert isinstance(key,slice) and key.start==1000010 and key.stop==1000011
            return [5]
    tokens=Tokens();request=NS(token_ids=tokens,len_token_ids=1000012,len_input=10,real_committed=range(1000000))
    new,count=bounded_normal_tokens(request)
    assert new==[5] and count==1000001 and len(tokens.read)==2


@pytest.mark.parametrize('timing',[False,True])
def test_actual_native_async_full_eos_and_drain_replays(monkeypatch,timing):
    original=full_engine(monkeypatch);original.step(original.scheduler);original.step(original.scheduler);original.drain_full()
    candidate=full_engine(monkeypatch);candidate.__class__=HostEngine;candidate.prof=ComponentProfile(False);candidate.timing_only=timing
    candidate.sampler=ModeSampler(candidate)
    if timing:
        for r in candidate.scheduler.active_requests:r.real_trace=[]
    candidate.step(candidate.scheduler);candidate.step(candidate.scheduler);candidate.drain_full()
    assert candidate.model.calls==original.model.calls
    assert [(r.real_committed,r.real_finish) for r in candidate.completed]==[(r.real_committed,r.real_finish) for r in original.completed]
    assert all(len(r.real_trace)==(0 if timing else 3) for r in candidate.completed)


def fixture():
    meta={'token_indptr':array.array('i',[0,1,3]),'kv_indptr':array.array('i',[0,5,12]),'kv_len_arr':array.array('i',[5,7])}
    gpu={name:torch.tensor(list(values),dtype=torch.int32) for name,values in meta.items()}
    return meta,gpu


def test_host_triplet_aliases_existing_arrays_and_audits_exact_values():
    meta,gpu=fixture();triplet=tuple(gpu[k] for k in meta);host=host_triplet(meta,gpu,triplet,audit=True)
    assert all(t.device.type=='cpu' and torch.equal(t,arg) for t,arg in zip(host,triplet))
    meta['kv_len_arr'][0]=9;assert host[-1][0]==9
    with pytest.raises(RuntimeError,match='values differ'):host_triplet(meta,gpu,triplet,audit=True)


def test_host_triplet_rejects_stale_gpu_binding_and_missing_host_context():
    meta,gpu=fixture();args=tuple(gpu[k] for k in meta)
    with pytest.raises(RuntimeError,match='current prepared'):host_triplet(meta,gpu,(args[0].clone(),*args[1:]))
    with pytest.raises(RuntimeError,match='no current'):host_triplet(None,gpu,args)
    meta['kv_len_arr']=array.array('q',[5,7])
    with pytest.raises(RuntimeError,match='buffer dtype'):host_triplet(meta,gpu,args)


def native_plan():
    path=Path(__file__).resolve().parents[1]/'third_party/flashinfer-ai/flashinfer/attention.py';source=path.read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='BatchAttention')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='plan')
    namespace=dict(torch=torch,MaskMode=NS(CAUSAL=NS(value=1),NON_CAUSAL=NS(value=0)),PosEncodingMode={'NONE':NS(value=0)})
    # Compile with the real filename so inspect.getsource can retrieve the exact native method.
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
    import inspect
    return namespace['plan'],inspect.getsource(namespace['plan'])


def test_exact_native_planner_old_new_inputs_and_plan_info_match(monkeypatch):
    fn,source=native_plan();assert '_tinyml_host_triplet' in plan_from_host_source(source)
    with pytest.raises(ValueError):plan_from_host_source('def plan(self): pass')
    calls=[];sync=[]
    def plan(*args):
        values=[a.tolist() for a in args[3:6]];calls.append(values);return torch.tensor([sum(sum(v) for v in values)],dtype=torch.int64)
    wrapper=NS(_jit_module=NS(plan=plan),float_workspace_buffer=None,int_workspace_buffer=None,page_locked_int_workspace_buffer=None)
    wrapper.plan=MethodType(fn,wrapper)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:NS(synchronize=lambda:sync.append(1)))
    meta,gpu=fixture();stats=dict(plan_calls=0,audited_calls=0)
    install_host_planner(wrapper,lambda:(meta,gpu),audit=True,stats=stats)
    wrapper.plan(gpu['token_indptr'],gpu['kv_indptr'],gpu['kv_len_arr'],8,2,128,128,1,causal=True)
    assert len(calls)==2 and calls[0]==calls[1] and stats==dict(plan_calls=1,audited_calls=1) and len(sync)==1
    # Another wrapper without diagnostic audit makes no device round-trip sync.
    wrapper2=NS(_jit_module=NS(plan=plan),float_workspace_buffer=None,int_workspace_buffer=None,page_locked_int_workspace_buffer=None)
    wrapper2.plan=MethodType(fn,wrapper2);install_host_planner(wrapper2,lambda:(meta,gpu),audit=False,stats=stats)
    wrapper2.plan(gpu['token_indptr'],gpu['kv_indptr'],gpu['kv_len_arr'],8,2,128,128,1,causal=True)
    assert len(sync)==1 and stats['plan_calls']==2 and stats['audited_calls']==1


def test_host_replay_gate_keeps_strict_token_rules_and_audit_disqualification(tmp_path):
    import importlib.util,json
    from test_real_modes_cli import fixtures
    from qspec.sparsespec_check import fingerprint
    from qspec.w4_overlay import digest
    roots=fixtures(tmp_path);root=roots[1];result=json.loads((root/'result.json').read_text())
    for folder in roots:
        with (folder/'iterations.jsonl').open('a') as f:f.write(json.dumps(dict(phase='draft',batch=8,contexts=[10]*8,wall_seconds=.1))+'\n')
    def update(audit=False):
        result['configuration'].update(host_fastpath='host_metadata_and_bounded_collection_v1',audit_host_plan=audit)
        result['host_fastpath']=dict(policy='host_metadata_and_bounded_collection_v1',audit=audit,plan_calls=1,audited_calls=1 if audit else 0)
        plan=json.loads((root.parent/'plan.json').read_text());plan['config']=result['configuration'];plan.pop('fingerprint',None)
        plan['fingerprint']=fingerprint(plan);result['fingerprint']=plan['fingerprint']
        (root.parent/'plan.json').write_text(json.dumps(plan));(root/'result.json').write_text(json.dumps(result))
    path=Path(__file__).resolve().parents[1]/'scripts/check_real_host_parity.py'
    spec=importlib.util.spec_from_file_location('host_replay_test',path);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    update();assert checker.compare(*roots)['timing_candidate_eligible_after_replay']
    update(True);assert not checker.compare(*roots)['timing_candidate_eligible_after_replay']
    records=[__import__('json').loads(l) for l in (root/'records.jsonl').read_text().splitlines()]
    records[1]['output_ids'][0]=8;(root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    result['records_sha256']=digest(root/'records.jsonl');update()
    with pytest.raises(ValueError,match='output_ids'):checker.compare(*roots)
