"""CPU replay/mutation checks for isolated timing and component profiling modes."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from qspec.real_native import RealNativeEngine
from qspec.real_modes import ModeEngine, alternating_budget
from qspec.real_native_sampling import NativeRealSampler
from qspec.real_modes_sampling import ModeSampler
from qspec.real_profile import ComponentProfile
from qspec.real_selection import selection_rows,SelectionBoundsError
from qspec.real_modes_selection import CHEAP_ROWS,ModeSelectionDispatcher
from qspec.real_sampling import RequestRNG
from test_real_native import full_engine,Role
from test_real_selection import fixture


def round_replay(kind):
    engine=NS(batch=8,k=2,arm='w4_sparse',warp=dict(temperature=.6,top_k=20,top_p=.95),
        model=NS(target=object(),draft=object()),prof=ComponentProfile(False),timing_only=kind=='timing')
    engine.stage_rows=kind=='staged';engine.parallel_cdf=kind=='staged';engine.model.device='cpu'
    sampler=NativeRealSampler(engine) if kind=='original' else ModeSampler(engine)
    requests=[NS(status=Role.DRAFT,real_rng=RequestRNG(i),real_q=[],real_proposals=[],real_q_roles=[]) for i in range(8)]
    scheduler=NS(active_requests=requests,async_on=True);gen=torch.Generator().manual_seed(812)
    qs=[];proposals=[]
    for _ in range(2):
        sampler.prepare(scheduler,dict(token_indptr=list(range(9))),engine.model.draft)
        # BF16 ties and real top-k/top-p path; exactly the same external logits.
        logits=torch.randn((8,32),generator=gen).bfloat16()
        ids,q=sampler(logits,None,8);qs.append(q);proposals.append(ids)
    for r in requests:r.status=Role.VERIFY
    sampler.prepare(scheduler,dict(token_indptr=list(range(0,25,3))),engine.model.target)
    bonus,p=sampler(torch.randn((24,32),generator=gen).bfloat16(),None,24)
    for r in requests:r.status=Role.STALL
    output=sampler.reject(draft_token_ids=torch.stack(proposals,1).flatten().int(),num_draft_tokens=np.array([2]*8),
        cu_num_draft_tokens=torch.arange(1,9)*2,max_spec_len=10,draft_probs=torch.stack(qs,1).reshape(16,32),
        target_probs=p.reshape(8,3,32)[:,:2].reshape(16,32),bonus_token_ids=bonus.reshape(8,3)[:,-1].int())
    return sampler,requests,(output,p,torch.stack(qs),torch.stack(proposals)),[r.real_rng.state() for r in requests]


def test_actual_q_math_tokens_and_rng_states_equal_both_modes():
    original=round_replay('original')
    assert any(r.real_first_reject<2 for r in original[1])
    for mode in ('instrumented','timing','staged'):
        actual=round_replay(mode)
        assert all(torch.equal(x,y) for x,y in zip(actual[2],original[2]))
        assert actual[3]==original[3]
        assert [r.real_first_reject for r in actual[1]]==[r.real_first_reject for r in original[1]]
        assert actual[0].sentinel_rounds==(0 if mode=='timing' else 8)
        assert all(bool(r.real_q)==(mode!='timing') for r in actual[1])
        rows=actual[1][0].real_verify[0].materialize()
        assert (all(row is None for row in rows))==(mode=='timing')


@pytest.mark.parametrize('timing_only',[False,True])
def test_actual_native_full_methods_keep_lookahead_eos_and_drain(monkeypatch,timing_only):
    original=full_engine(monkeypatch)
    original.step(original.scheduler);original.step(original.scheduler);original.drain_full()
    candidate=full_engine(monkeypatch);candidate.__class__=ModeEngine
    candidate.prof=ComponentProfile(False);candidate.timing_only=timing_only;candidate.sampler=ModeSampler(candidate)
    if timing_only:
        for r in candidate.scheduler.active_requests:r.real_trace=[]
    candidate.step(candidate.scheduler);candidate.step(candidate.scheduler);candidate.drain_full()
    assert candidate.model.calls==original.model.calls
    assert [r.real_committed for r in candidate.completed]==[r.real_committed for r in original.completed]
    assert [r.real_finish for r in candidate.completed]==['eos']*8
    assert all(len(r.real_trace)==(0 if timing_only else 3) for r in candidate.completed)
    assert candidate.last_ids is None and not candidate.scheduler.active_requests
    assert [{k:r[k] for k in ('phase','batch','contexts')} for r in candidate.iterations]==[
        {k:r[k] for k in ('phase','batch','contexts')} for r in original.iterations]


@pytest.mark.parametrize('timing_only',[False,True])
def test_selection_compaction_grid_and_offsets_equal(timing_only):
    f=fixture();scheduler=NS(active_requests=f.requests,kv_pool=f.pool)
    adapter=ModeSelectionDispatcher(f.cache,scheduler,None,timing_only=timing_only,prof=ComponentProfile(False))
    adapter.dispatch_update_selected_indices(wrappers=[None,f.topk],selected_indices_metadatas=f.metas,
        spec_cache_args=f.args,input_metadata=f.previous,device='cpu')
    expected,count=selection_rows(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)
    assert f.topk.calls[0]['num_requests']==len(expected)==7
    assert f.topk.calls[0]['in_idx_start_pos'].tolist()==[r['in_idx_start'] for r in expected]
    assert f.cache.update_selected_indices_kernel.calls[0][0]==(1,7,1)


@pytest.mark.parametrize('mutation',['k','pointer','owner','indices','score'])
def test_timing_selection_keeps_cheap_safety_checks(mutation):
    f=fixture()
    if mutation=='k':f.metas[0]['num_selected_tokens']=9999
    elif mutation=='pointer':f.metas[0]['ptr']+=4
    elif mutation=='owner':f.requests[0].kv_cache_ptr=None
    elif mutation=='indices':f.previous['_real_all_kv_indices_gpu_ptr']+=4
    else:f.previous['verify_kv_indptr'][0]=512*1024
    with pytest.raises(SelectionBoundsError):CHEAP_ROWS(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)


def test_only_expensive_page_scan_removed_and_original_globals_unmodified():
    f=fixture();f.requests[0].kv_cache_ptr.indices[0]=99999
    with pytest.raises(SelectionBoundsError,match='physical pages'):selection_rows(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)
    rows,count=CHEAP_ROWS(f.cache,f.metas,f.args,f.previous,f.requests,f.pool)
    assert len(rows)==7 and count==8
    assert RealNativeEngine.new_scheduler.__globals__['SafeSelectionDispatcher'].__name__=='SafeSelectionDispatcher'


def test_disabled_profile_never_reads_clock_or_creates_events(monkeypatch):
    def bad(*a,**kw):raise AssertionError('Disabled profiler used clock/CUDA')
    monkeypatch.setattr(torch.cuda,'Event',bad)
    import qspec.real_profile as mod
    monkeypatch.setattr(mod.time,'perf_counter',bad);monkeypatch.setattr(mod.time,'process_time',bad)
    prof=ComponentProfile(False);prof.begin()
    assert prof.call('model',lambda:17,gpu=True)==17
    with prof.scope('q',gpu=True):pass
    row={};prof.end(row);prof.flush(force=True)
    assert row=={} and not prof.pending


def test_profile_defers_device_read_and_keeps_nested_spans_separate(monkeypatch):
    ready=[False];events=[]
    class Event:
        def __init__(self,**kw):events.append(self)
        def record(self):pass
        def query(self):return ready[0]
        def elapsed_time(self,other):return 3.
    monkeypatch.setattr(torch.cuda,'Event',Event);monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    prof=ComponentProfile(True);prof.begin()
    with prof.scope('total'):
        prof.call('model',lambda:None,gpu=True)
    row={};prof.end(row);prof.flush()
    assert len(prof.pending)==1 and row['components']['model']['cuda_stream_seconds']==0
    ready[0]=True;prof.flush()
    assert not prof.pending and row['components']['model']['cuda_stream_seconds']==.003
    assert row['components']['total']['calls']==1
    assert 'not throughput evidence' in prof.summary()['interpretation']


def test_profile_selection_measures_topk_and_index_write_without_changing_grids(monkeypatch):
    class Event:
        def __init__(self,**kw):pass
        def record(self):pass
        def query(self):return True
        def elapsed_time(self,other):return 1.
    monkeypatch.setattr(torch.cuda,'Event',Event);monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    f=fixture();prof=ComponentProfile(True);prof.begin()
    adapter=ModeSelectionDispatcher(f.cache,NS(active_requests=f.requests,kv_pool=f.pool),None,timing_only=False,prof=prof)
    adapter.dispatch_update_selected_indices(wrappers=[None,f.topk],selected_indices_metadatas=f.metas,
        spec_cache_args=f.args,input_metadata=f.previous,device='cpu')
    row={};prof.end(row);prof.flush(force=True)
    assert f.topk.calls[0]['num_requests']==7 and f.cache.update_selected_indices_kernel.calls[0][0]==(1,7,1)
    assert row['components']['selection_topk']['cuda_stream_seconds']==.001
    assert row['components']['selection_index_write']['cuda_stream_seconds']==.001
    assert row['components']['selection_guards']['calls']==1


def test_forced_budget_choices_are_per_request_and_staggered_by_slot():
    assert [alternating_budget(0, i) for i in range(4)] == [.05, .20, .05, .20]
    assert [alternating_budget(1, i) for i in range(4)] == [.20, .05, .20, .05]
    # Slot zero refills as the request in slot one enters its third selection.
    assert (alternating_budget(0, 0), alternating_budget(1, 2)) == (.05, .20)
