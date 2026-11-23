"""Independent canned records for exact versus steady-cycle P2 analysis."""
import copy
from collections import Counter
import pytest

from qspec.scaling_analysis import analyze,fingerprint,reconstruct


def record(mode):
    unit=dict(name=mode,batch=2,context=8192,k=8,mode=mode,scheduler='naive',seed=1)
    phases=['target']*10 if mode=='full' else ['draft']*8+['verify','stall']
    rows=[]
    for phase in phases:
        q=0 if phase=='stall' else 18 if phase=='verify' else 2
        rows.append(dict(phase=phase,request_phases={'NORMAL' if phase=='target' else phase.upper():2},
                         host_loop_ms=2.,model_device_ms=1. if q else None,forward_queries=q,
                         captured_queries=q,padded_queries=0,context_min=8192,context_max=8200))
    # Full:20 tokens/.100s; Pillar14 tokens/.070s. Both200tok/s despite shorter Pillar loops.
    tokens=20 if mode=='full' else 14;seconds=.1 if mode=='full' else .07
    phase_summary={}
    for phase,count in Counter(phases).items():
        device=[] if phase=='stall' else [1.]*count
        phase_summary[phase]=dict(iterations=count,fraction=count/10,
                                 host_loop_ms=dict(n=count,mean=2.,min=2.,max=2.),
                                 model_device_ms=dict(n=len(device),mean=1. if device else None,
                                                      min=1. if device else None,max=1. if device else None))
    return dict(unit=unit,status='measured',engine_seconds=seconds,iteration_records=rows,iterations=10,
                endpoint_slots=dict(start=[32,32],end=[32+tokens//2]*2),logical_output_tokens=tokens,
                logical_output_tokens_per_request=[tokens//2]*2,output_tokens_per_second=tokens/seconds,
                milliseconds_per_engine_iteration=seconds*100,model_forward_calls=10 if mode=='full' else 9,
                stall_only_iterations=0 if mode=='full' else 1,forward_query_rows=sum(r['forward_queries'] for r in rows),
                padded_query_rows=0,graph_captured_query_fraction=1.,phases=phase_summary,
                request_phase_fractions={('NORMAL' if k=='target' else k.upper()):v/10 for k,v in Counter(phases).items()},
                context_range=[8192,8200],rounds=0 if mode=='full' else 2,
                E_R=None if mode=='full' else 7.,mean_proposals=None if mode=='full' else 8.,
                mean_accepted=None if mode=='full' else 6.,proposal_acceptance=None if mode=='full' else .75)


def bundle():
    f,p=record('full'),record('pillar')
    gate=dict(unit=dict(name='gate',mode='kernel_smoke'),status='kernel_gate_pass')
    plan=dict(config=dict(decode_tokens=7),units=[gate['unit'],f['unit'],p['unit']],source_hashes={})
    plan['fingerprint']=fingerprint(plan)
    for r in (gate,f,p):r.update(configuration=plan['config'],fingerprint=plan['fingerprint'])
    return plan,[gate,f,p]


def test_exact_and_k_plus_two_steady_identity_includes_stall():
    plan,rs=bundle();report=analyze(plan,rs);r=report['pairs'][0]
    assert report['status']=='complete'
    assert r['measured_speedup']==pytest.approx(1.)
    assert r['k_plus_2_steady_speedup']==pytest.approx(1.)
    assert r['k_plus_2_break_even_loop_ratio']==pytest.approx(.7)
    assert r['loop_time_ratio']==pytest.approx(.7)
    assert report['units'][1]['stall_only_iterations']==1


def test_boundary_difference_does_not_force_round_and_window_tokens_equal():
    plan,rs=bundle();p=rs[2]
    p['endpoint_slots']['end']=[40,40];p['logical_output_tokens']=16
    p['logical_output_tokens_per_request']=[8,8];p['output_tokens_per_second']=16/.07
    report=analyze(plan,rs);r=report['pairs'][0]
    assert r['measured_speedup']==pytest.approx(8/7)
    assert r['k_plus_2_steady_speedup']==pytest.approx(1.)
    assert report['units'][1]['output_minus_saved_round_tokens']==2


def test_zero_runtimes_or_changed_batch_rejected():
    r=record('pillar');r['engine_seconds']=0
    with pytest.raises(ValueError):reconstruct(r)
    r=record('pillar');r['iteration_records'][0]['request_phases']={'DRAFT':1}
    with pytest.raises(ValueError,match='batch'):reconstruct(r)


def test_saved_wrong_rate_or_capture_count_rejected():
    r=record('pillar');r['output_tokens_per_second']*=2
    with pytest.raises(ValueError,match='output_tokens_per_second'):reconstruct(r)
    r=record('pillar');r['iteration_records'][0]['captured_queries']=3
    with pytest.raises(ValueError,match='graph'):reconstruct(r)


def test_missing_gate_or_cross_plan_result_rejected():
    plan,rs=bundle()
    with pytest.raises(ValueError,match='gate'):analyze(plan,rs[1:])
    rs[2]['fingerprint']='other'
    with pytest.raises(ValueError,match='Mixed'):analyze(plan,rs)


def test_pending_and_skipped_cells_are_coverage_not_zero_speedup():
    plan,rs=bundle();report=analyze(plan,rs[:2])
    assert report['status']=='pending' and report['pairs']==[]
    skip={k:v for k,v in rs[2].items() if k in ('unit','configuration','fingerprint')}
    skip['status']='skipped_runtime_oom'
    report=analyze(plan,[*rs[:2],skip])
    assert report['status']=='complete' and report['pairs']==[]
    assert report['coverage'][2]['status']=='skipped_runtime_oom'


def test_duplicate_or_corrupt_plan_rejected():
    plan,rs=bundle()
    with pytest.raises(ValueError,match='duplicate'):analyze(plan,rs+[copy.deepcopy(rs[2])])
    plan['config']['changed']=True
    with pytest.raises(ValueError,match='Corrupt'):analyze(plan,rs)


def test_mixed_iteration_label_must_match_actual_request_counts():
    r=record('pillar');r['iteration_records'][0]['request_phases']={'DRAFT':1,'VERIFY':1}
    with pytest.raises(ValueError,match='phase label'):reconstruct(r)
