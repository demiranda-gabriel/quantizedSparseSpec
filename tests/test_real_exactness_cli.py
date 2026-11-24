"""Teacher checker CLI dry-run validates plan/record/trace linkage without loading weights."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from qspec.real_trace import save_trace
from qspec.real_workload import fp
from qspec.w4_overlay import digest


@pytest.fixture
def teacher_fixture(tmp_path,monkeypatch):
    code=Path(__file__).resolve().parents[1];path=code/'scripts/check_aligned_real_exactness.py'
    spec=importlib.util.spec_from_file_location('teacher_cli_fixture',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    project=tmp_path/'project';cache=project/'hf_cache/hub/models--Qwen--Qwen3-1.7B/refs';cache.mkdir(parents=True)
    (cache/'main').write_text('fixture_revision')
    for name in ('scripts/check_aligned_real_exactness.py','qspec/real_exactness.py','qspec/spec.py'):
        target=project/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text((code/name).read_text())
    run=tmp_path/'run';unit=run/'b8_w4_sparse';unit.mkdir(parents=True);support=unit/'trace.npz'
    save_trace(support,[(np.array([2],np.int32),np.array([1.],np.float32))])
    record=dict(entry=dict(observation_id='fixture',prompt_token_ids=[1]),output_ids=[2],target_support_file=str(support),target_support_sha256=digest(support))
    (unit/'records.jsonl').write_text(json.dumps(record)+'\n')
    cfg=dict(model='Qwen/Qwen3-1.7B',model_revision='fixture_revision',sampling=dict(temperature=.6,top_k=20,top_p=.95),shape=dict(vocab_size=3))
    u=dict(name=unit.name);plan=dict(config=cfg,units=[u]);plan['fingerprint']=fp(plan)
    (run/'plan.json').write_text(json.dumps(plan))
    result=dict(status='measured',configuration=cfg,unit=u,fingerprint=plan['fingerprint'],records_sha256=digest(unit/'records.jsonl'),output_tokens=1,trace_rows=1)
    (unit/'result.json').write_text(json.dumps(result))
    monkeypatch.setattr(module,'PROJECT',project)
    monkeypatch.setattr(sys,'argv',[str(path),'--run',str(run),'--unit',unit.name,'--dry-run'])
    return module,run,unit,result


def test_complete_teacher_dry_run_checks_linkage_and_writes_policy(teacher_fixture,capsys):
    module,run,unit,_=teacher_fixture;module.main();printed=json.loads(capsys.readouterr().out)
    assert printed['status']=='dry_run' and printed['observations']==1 and printed['tokens']==1
    plan=json.loads((run/'exactness'/unit.name/'plan.json').read_text())
    assert plan['policy']['total_variation']==.02 and plan['policy']['max_probability_error']==.01
    assert plan['policy']['rule'].startswith('Every output token')


@pytest.mark.parametrize('mutation',['result_identity','record_hash','trace_hash','missing_output'])
def test_teacher_dry_run_rejects_broken_identity_or_coverage(teacher_fixture,mutation):
    module,_,unit,result=teacher_fixture
    if mutation=='result_identity':result['fingerprint']='wrong'
    elif mutation=='record_hash':(unit/'records.jsonl').write_text('changed\n')
    elif mutation=='trace_hash':(unit/'trace.npz').write_bytes(b'changed')
    else:result['output_tokens']=2
    (unit/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):module.main()
