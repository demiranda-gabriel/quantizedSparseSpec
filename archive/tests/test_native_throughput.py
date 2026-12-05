import copy
import pytest
from qspec_archive.native_throughput import make_plan,summarize,graph_counters


def test_numpy_graph_bucket_counters_serialize_through_worker_writer(tmp_path):
    import json
    import numpy as np
    from types import SimpleNamespace
    from qspec.generation import atomic_json
    model=SimpleNamespace(num_total_tokens=5,num_captured_tokens=np.int64(5),num_padded_tokens=np.int64(1))
    before=graph_counters(model)
    model.num_total_tokens=18345;model.num_captured_tokens=np.int64(18345);model.num_padded_tokens=np.int64(1551)
    after=graph_counters(model);delta={k:count-before[k] for k,count in after.items()}
    assert all(type(value) is int for value in delta.values())
    output=tmp_path/'result.json';atomic_json(output,dict(graph_token_counts=delta))
    assert json.loads(output.read_text())['graph_token_counts']==dict(num_total_tokens=18340,num_captured_tokens=18340,num_padded_tokens=1550)


def parent():
    units=[]
    for n,b in enumerate([8,8,4]):
        for mode in ['full','pillar']:
            units.append(dict(name=f'greedy_{mode}_{n:02d}',suite='greedy',mode=mode,seed=11+n,
                              inputs=[dict(problem_id=str(i),prompt_token_ids=[1,2]) for i in range(b)]))
    return dict(fingerprint='original',config=dict(batch=8,cap=16384,top_k=20,top_p=.95,cuda_graph=False,
                code_commit='old',source_hashes={'old':'hash'}),units=units)


def plan(**kw):return make_plan(parent(),parent_path='/original',source_hashes={'new':'hash'},**kw)


def test_plan_preserves_original_cohort_seed_cap_without_tail_or_mutation():
    original=parent();saved=copy.deepcopy(original)
    p=make_plan(original,parent_path='/original',source_hashes={})
    assert original==saved and len(p['units'])==4
    assert [(u['mode'],u['seed']) for u in p['units']]==[('full',11),('pillar',11),('full',12),('pillar',12)]
    assert p['config']['cap']==16384 and p['config']['cuda_graph'] and p['config']['async_cpu']
    assert p['config']['assertions_enabled'] and p['config']['top_k']==20 and p['config']['top_p']==.95
    assert 'FAIL' in p['label'] and p['config']['parent_code_commit']=='old'


def test_native_sampler_is_explicitly_a_changed_distribution():
    p=plan(sampler='native')
    assert p['config']['top_k']==0 and p['config']['top_p']==1.
    assert p['config']['sampler_backend']=='native' and 'changes sampled target' in p['scope']
    assert p['fingerprint']!=plan()['fingerprint']


def test_memory_variant_preserves_inputs_and_is_separate_immutable_plan():
    a,b=plan(),plan(mem_fraction=.75)
    assert a['units']==b['units']
    assert a['config']['mem_fraction']==.85 and b['config']['mem_fraction']==.75
    assert b['config']['top_k']==a['config']['top_k'] and b['config']['top_p']==a['config']['top_p']
    assert b['fingerprint']!=a['fingerprint'] and 'fraction0.75' in b['scope']


@pytest.mark.parametrize('fraction',[0.,1.,float('nan'),float('inf')])
def test_invalid_memory_fraction_rejected(fraction):
    with pytest.raises(ValueError,match='mem_fraction'):plan(mem_fraction=fraction)


def test_eager_control_has_same_cohort_and_separate_fingerprint():
    a,b=plan(),plan(execution='eager')
    assert a['units']==b['units'] and not b['config']['cuda_graph'] and not b['config']['async_cpu']
    assert a['fingerprint']!=b['fingerprint']


def test_mismatched_peer_seed_is_rejected():
    p=parent();p['units'][1]['seed']+=1
    with pytest.raises(ValueError,match='Unpaired'):make_plan(p,parent_path='/original',source_hashes={})


def result(p,u,seconds,tokens):
    return dict(unit=u,fingerprint=p['fingerprint'],engine_seconds=seconds,records=[dict(total_tokens=tokens) for _ in range(8)])


def test_summary_uses_total_tokens_over_total_time_and_never_passes_correctness():
    p=plan();us=p['units']
    rows=[result(p,us[0],1,10),result(p,us[1],2,10),result(p,us[2],9,10),result(p,us[3],1,10)]
    s=summarize(p,rows);g=s['aggregates'][0]
    assert s['status']=='complete' and g['observed_ratio']==pytest.approx(10/3)
    assert s['pairs'][0]['observed_ratio']==.5 and s['pairs'][1]['observed_ratio']==9
    assert 'FAIL unchanged' in s['strict_correctness']


def test_stale_duplicate_and_nonfinite_result_rejected():
    p=plan();r=result(p,p['units'][0],1,10)
    with pytest.raises(ValueError,match='duplicate'):summarize(p,[r,r])
    r['fingerprint']='stale'
    with pytest.raises(ValueError,match='Incompatible'):summarize(p,[r])
    r['fingerprint']=p['fingerprint'];r['engine_seconds']=float('nan')
    with pytest.raises(ValueError,match='Nonpositive'):summarize(p,[r])


def test_incomplete_pairs_do_not_become_ratios():
    p=plan();s=summarize(p,[result(p,p['units'][0],1,10)])
    assert s['status']=='pending' and not s['pairs'] and not s['aggregates']
