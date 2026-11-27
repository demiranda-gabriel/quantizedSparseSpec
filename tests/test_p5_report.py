"""P5 controls are paired with the successful allocation and exact pool geometry."""
from scripts.report_p5 import base_control, identity


def result(arm, k=4, memory=10):
    return dict(configuration=dict(model_revision='revision', workload_fingerprint='same',
                    sampling={'top_k':20}, timing_only=True, budget=.2),
                unit=dict(batch=8, arm=arm, k=k), accuracy=dict(cap=4096),
                target_weight_content_fingerprint='weights', kv_capacity=memory, gpu_total_bytes=100,
                charged_resources={'total':5}, role_graph_banks={'target':[8,8*(k+1),256]})


def test_control_uses_actual_overlap_and_identical_memory():
    name='head_b8_c4096_r1_s20k6'
    candidate=result('w4_sparse',6)
    old='head_b8_c4096_r1_base'
    runs={key:(r,None,None) for key,r in [(name,candidate),(old,result('bf16_full')),
          ('overlapping',result('bf16_full')),('different_pool',result('bf16_full',memory=11))]}
    spans={name:(10,20),old:(1,5),'overlapping':(18,25),'different_pool':(10,20)}
    selected,_,overlap=base_control(name,candidate,runs,spans)
    assert (selected,overlap)==('overlapping',2)
    del runs['overlapping']
    selected,_,overlap=base_control(name,candidate,runs,spans)
    assert (selected,overlap)==(old,0)


def test_base_token_equality_requires_identical_graph_geometry():
    assert identity(result('bf16_full',4))!=identity(result('bf16_full',8))


def test_short_cap_separates_scored_and_all_slot_winners():
    import pytest
    from scripts.report_p5 import short_cap_results

    settings=[('base','bf16_full',4,100,90),('fullk4','w4_full',4,110,91),
              ('fullk6','w4_full',6,108,98),('s20k4','w4_sparse',4,118,92),
              ('s20k6','w4_sparse',6,116,96)]
    rows=[dict(run='short_b32_c1024_r1_'+name,setting=arm,k=k,batch=32,cap=1024,
               all_slot_tokens_per_second=a,scored_tokens_per_second=s,all_slot_ratio_to_base=a/100,
               scored_ratio_to_base=s/90,truncations=50,scored_requests=60) for name,arm,k,a,s in settings]
    group,=short_cap_results(rows)
    assert group['all_slot_winner']==rows[3]['run'] and group['scored_winner']==rows[2]['run']
    with pytest.raises(ValueError,match='Incomplete short-cap'):
        short_cap_results(rows[:-1])
