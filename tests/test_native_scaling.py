"""CPU checks of P2 accounting; no native/GPU imports."""
from types import SimpleNamespace
import pytest

from qspec.native_scaling import classify, logical_output_slots, paired_summary, prompt_ids, requirements, summarize_window


def row(phase='draft',queries=8,counts=None):
    return dict(phase=phase,request_phases=counts or {phase.upper():8},host_loop_ms=2.,
                model_device_ms=1. if queries else None,forward_queries=queries,captured_queries=queries,
                padded_queries=0,context_min=8192,context_max=8200)


def test_async_stall_counts_in_iteration_denominator_and_request_fractions():
    rows=[row(),row('verify',72),row('stall',0)]
    d=summarize_window(dict(mode='pillar'),rows,.012,[32]*8,[39]*8,[dict(proposed=8,appended=7)]*8,8)
    assert d['iterations']==3 and d['model_forward_calls']==2 and d['stall_only_iterations']==1
    assert d['milliseconds_per_engine_iteration']==4.
    assert d['logical_output_tokens']==56 and d['output_tokens_per_second']==56/.012
    assert d['E_R']==7 and d['mean_accepted']==6 and d['proposal_acceptance']==.75
    assert d['request_phase_fractions']['STALL']==1/3
    assert d['phases']['stall']['model_device_ms']['n']==0


def test_provisional_drafts_do_not_count_as_committed_output():
    r=SimpleNamespace(token_ids=list(range(120)),len_input=100,len_draft_probs=8)
    assert logical_output_slots(r)==12
    r.len_draft_probs=0
    assert logical_output_slots(r)==20


def test_changed_active_batch_rejects_measurement():
    r=row(counts={'DRAFT':7})
    with pytest.raises(ValueError,match='Active batch'):
        summarize_window({},[r],1,[0]*8,[1]*8,[],8)


def test_invalid_endpoints_and_nonpositive_time_rejected():
    with pytest.raises(ValueError):summarize_window({},[row()],0,[0]*8,[1]*8,[],8)
    with pytest.raises(ValueError):summarize_window({},[row()],1,[2]*8,[1]*8,[],8)
    with pytest.raises(ValueError):summarize_window({},[row()],1,[0]*7,[1]*8,[],8)


def test_reserve_includes_growth_and_speculative_suffix():
    r=requirements(64,4096,256,32,12)
    assert r['tokens']>64*(4096+256+32+12)
    assert r['tokens']<284613
    assert requirements(32,16384,256,32,8)['tokens']>284613


@pytest.mark.parametrize('k',[0,13])
def test_unsupported_stride_rejected(k):
    with pytest.raises(ValueError):requirements(8,8192,256,32,k)


def test_mixed_iteration_does_not_get_reported_as_pure_draft():
    assert classify({'DRAFT':7,'VERIFY':1},'pillar')=='mixed'
    assert classify({'NORMAL':8},'full')=='target'
    assert classify({'STALL':8},'pillar')=='stall'


def test_synthetic_prompts_reproducible_and_in_range():
    a=prompt_ids(2048,151936,3)
    assert len(a)==2048 and min(a)>=100 and max(a)<150936
    assert a==prompt_ids(2048,151936,3) and a!=prompt_ids(2048,151936,4)


def test_pairing_uses_output_rates_not_inverse_iteration_times():
    f=dict(status='measured',unit=dict(mode='full',batch=8,context=8192),
           milliseconds_per_engine_iteration=9.,output_tokens_per_second=800.)
    p=dict(status='measured',unit=dict(mode='pillar',batch=8,context=8192,k=8,scheduler='greedy'),
           milliseconds_per_engine_iteration=6.,output_tokens_per_second=700.,E_R=7.)
    skip=dict(status='skipped_pool_capacity',unit=dict(mode='pillar',batch=64,context=16384))
    gate=dict(status='kernel_gate_pass',unit=dict(mode='kernel_smoke'))
    rs=paired_summary([f,p,skip,gate])
    assert len(rs)==1 and rs[0]['observed_ratio']==.875
