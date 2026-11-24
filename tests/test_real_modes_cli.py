"""Replay gate must reject subtle seeded/lifecycle/config mutations."""
import copy
import importlib.util
import json
from pathlib import Path
import pytest
from qspec.w4_overlay import digest
from qspec.sparsespec_check import fingerprint


def load(name):
    path=Path(__file__).resolve().parents[1]/'scripts'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def fixtures(tmp):
    roots=[tmp/'ref/unit',tmp/'cand/unit']
    records=[dict(entry=dict(observation_id='a',scored=True,seed=1,slot=0,prompt_token_ids=[9]),output_ids=[2,3],finish_reason='eos'),
             dict(entry=dict(observation_id='filler-0',scored=False,seed=2,slot=1,prompt_token_ids=[9]),output_ids=[4],finish_reason='none')]
    for i,root in enumerate(roots):
        root.mkdir(parents=True)
        (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (root/'rounds.jsonl').write_text(json.dumps(dict(accepted=1,bonus=False,first_reject=1,kv_after=10))+'\n')
        (root/'iterations.jsonl').write_text(json.dumps(dict(phase='stall',batch=8,contexts=[10]*8,wall_seconds=.1))+'\n')
        result=dict(status='measured',configuration=dict(cuda_launch_blocking=False,workload_fingerprint='abc',
            overlay_identity='same',overlay_path=str(root),overlay_files={'one':'sha'}),
            unit=dict(mode='pillar',arm='bf16_sparse',batch=8,k=2),target_weight_content_fingerprint='target',
            target_weights_unchanged=True,kv_capacity=100,gpu_total_bytes=1000,charged_resources={'total':99},
            role_graph_banks={'target':[8,24],'draft':[8]},output_tokens=3,scored_output_tokens=2,
            round_count=1,completed_scored=1,completed_fillers=0,censored_fillers=1,accuracy={'total':1,'correct':1},
            integration_gate={'status':'PASS'},trace_rows=3 if not i else 0,
            q_sentinel={'status':'PASS' if not i else 'disabled','checked_request_rounds':1 if not i else 0},
            records_sha256=digest(root/'records.jsonl'))
        if i:result['configuration'].update(timing_only=True,profile_components=False,measurement_mode='timing_only')
        plan=dict(config=result['configuration'],units=[result['unit']],source_hashes={})
        plan['fingerprint']=fingerprint(plan);result['fingerprint']=plan['fingerprint']
        (root.parent/'plan.json').write_text(json.dumps(plan))
        (root/'result.json').write_text(json.dumps(result))
    return roots


def test_replay_accepts_original_instrumented_and_isolated_timing_modes(tmp_path):
    roots=fixtures(tmp_path);report=load('check_real_modes_parity').compare(*roots)
    assert report['status']=='PASS' and report['timing_candidate_eligible_after_replay']
    assert 'HF gate FAIL remains' in report['scope']


@pytest.mark.parametrize('mutation',['token','filler','finish','seed','rollback','context','kv','warp','q_reference'])
def test_replay_rejects_semantic_or_lifecycle_change(tmp_path,mutation):
    roots=fixtures(tmp_path);root=roots[1]
    if mutation in ('token','filler','finish','seed'):
        rows=load('check_real_modes_parity').read_rows(root/'records.jsonl')
        if mutation=='token':rows[0]['output_ids'][0]=8
        elif mutation=='filler':rows[1]['output_ids'][0]=8
        elif mutation=='finish':rows[0]['finish_reason']='cap'
        else:rows[0]['entry']['seed']=5
        (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        data=json.loads((root/'result.json').read_text());data['records_sha256']=digest(root/'records.jsonl')
        (root/'result.json').write_text(json.dumps(data))
    elif mutation=='rollback':(root/'rounds.jsonl').write_text(json.dumps(dict(accepted=1,bonus=False,first_reject=1,kv_after=9))+'\n')
    elif mutation=='context':(root/'iterations.jsonl').write_text(json.dumps(dict(phase='stall',batch=8,contexts=[11]*8,wall_seconds=.1))+'\n')
    else:
        if mutation=='q_reference':root=roots[0]
        data=json.loads((root/'result.json').read_text())
        if mutation=='kv':data['kv_capacity']=99
        elif mutation=='warp':data['configuration']['workload_fingerprint']='def'
        else:data['q_sentinel']['checked_request_rounds']=0
        (root/'result.json').write_text(json.dumps(data))
    with pytest.raises(ValueError):load('check_real_modes_parity').compare(*roots)


def test_profile_output_is_not_timing_evidence_even_with_seed_parity(tmp_path):
    roots=fixtures(tmp_path);root=roots[1];data=json.loads((root/'result.json').read_text())
    data['configuration']['profile_components']=True;(root/'result.json').write_text(json.dumps(data))
    plan=json.loads((root.parent/'plan.json').read_text());plan['config']=data['configuration'];plan.pop('fingerprint')
    plan['fingerprint']=fingerprint(plan);data['fingerprint']=plan['fingerprint']
    (root.parent/'plan.json').write_text(json.dumps(plan));(root/'result.json').write_text(json.dumps(data))
    report=load('check_real_modes_parity').compare(*roots)
    assert report['status']=='PASS' and not report['timing_candidate_eligible_after_replay']


def test_component_aggregation_keeps_nested_scopes_separate(tmp_path):
    metric=dict(calls=1,host_wall_seconds=.01,cpu_process_seconds=.002,cuda_stream_seconds=.003)
    rows=[dict(phase='draft',contexts=[100]*8,wall_seconds=.02,components={'model_forward':metric,'sampling_warp':metric}),
          dict(phase='draft',contexts=[4000]*8,wall_seconds=.02,components={'model_forward':metric,'sampling_warp':metric})]
    (tmp_path/'iterations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (tmp_path/'profile.json').write_text(json.dumps(dict(enabled=True,outside_iteration={},interpretation='inclusive')))
    (tmp_path/'result.json').write_text(json.dumps(dict(unit={'arm':'bf16_sparse'},measurement_mode='instrumented')))
    report=load('analyze_real_components').analyze(tmp_path)
    group=next(r for r in report['table'] if r['median_context_bucket']=='all')
    assert group['loops']==2 and group['mean_loop_wall_ms']==20
    assert group['components']['model_forward']['per_loop_ms']['cuda_stream_seconds']==3
