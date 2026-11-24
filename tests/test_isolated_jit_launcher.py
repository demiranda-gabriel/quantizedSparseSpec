"""Private cache hook must leave engine/compiler settings and frozen files alone."""
import importlib.util,json,sys
from pathlib import Path
import pytest


def load():
    path=Path(__file__).resolve().parents[1]/'scripts/run_isolated_jit.py'
    spec=importlib.util.spec_from_file_location('isolated_jit_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_private_environment_changes_one_key_and_preserves_original_object(tmp_path):
    module=load();env=dict(FLASHINFER_WORKSPACE_BASE='shared',MAX_JOBS='3',CC='gcc-14',CUDA_HOME='/cuda',PYTHONPATH='native')
    calls=[]
    def original(*a,**kw):calls.append((a,kw));return env
    result=module.private_environment(original,tmp_path/'isolated',1,max_jobs=3)
    assert env['FLASHINFER_WORKSPACE_BASE']=='shared' and calls==[((1,),{'max_jobs':3})]
    assert result==dict(env,FLASHINFER_WORKSPACE_BASE=str(tmp_path/'isolated'))


@pytest.mark.parametrize('fail',[False,True])
def test_launcher_propagates_private_child_env_logs_and_restores_hook(tmp_path,monkeypatch,fail):
    module=load();monkeypatch.setattr(module,'PROJECT',tmp_path)
    parent=tmp_path/'controller.py';parent.write_text('pass\n');out=tmp_path/'result'
    from qspec import sparsespec_build
    original=lambda *a,**kw:dict(FLASHINFER_WORKSPACE_BASE='shared',MAX_JOBS='3')
    monkeypatch.setattr(sparsespec_build,'build_environment',original)
    argv=['launcher','--',str(parent),'--dry-run','--out',str(out)];monkeypatch.setattr(sys,'argv',argv)
    seen=[]
    def run(path,run_name):
        assert path==str(parent) and run_name=='__main__' and sys.argv[0]==str(parent)
        seen.append(sparsespec_build.build_environment())
        if fail:raise RuntimeError('synthetic controller failure')
    monkeypatch.setattr(module.runpy,'run_path',run)
    if fail:
        with pytest.raises(RuntimeError,match='synthetic'):module.main()
    else:module.main()
    record=json.loads((out/'jit_isolation.json').read_text())
    assert seen==[dict(FLASHINFER_WORKSPACE_BASE=record['workspace'],MAX_JOBS='3')]
    assert sparsespec_build.build_environment is original and sys.argv is argv
    assert len((out/'jit_isolation_history.jsonl').read_text().splitlines())==1 and parent.read_text()=='pass\n'
