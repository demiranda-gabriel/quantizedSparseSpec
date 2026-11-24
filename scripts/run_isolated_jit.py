"""Launch an unchanged GPU controller with a private per-output FlashInfer cache.

Usage: python run_isolated_jit.py -- code/scripts/controller.py ... --out ROOT
The existing native-child environment builder overrides HQ environment settings;
this process-local hook changes only its returned FlashInfer workspace. No live
cache is deleted or copied. Cold builds are setup, outside the engine ROI.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib,json,runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.w4_overlay import digest


def private_environment(original,workspace,*args,**kwargs):
    env=dict(original(*args,**kwargs));env['FLASHINFER_WORKSPACE_BASE']=str(workspace)
    return env


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if not command or command.count('--out')!=1:p.error('Supply a Python controller and one explicit --out ROOT')
    index=command.index('--out')
    if index+1>=len(command):p.error('--out needs a directory')
    parent=Path(command[0]).resolve();out=Path(command[index+1]).resolve()
    if not parent.is_file():p.error('Controller file does not exist')
    key=hashlib.sha256(str(out).encode()).hexdigest()[:20]
    workspace=PROJECT/'build_cache/sparsespec/isolated_runs'/key
    workspace.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    record=dict(policy='per_output_flashinfer_workspace_v1',output=str(out),workspace=str(workspace),
        parent=str(parent),parent_sha256=digest(parent),launcher_sha256=digest(__file__),
        scope='Only FlashInfer cache location differs. Frozen controller plan fingerprint is unchanged; cache launch provenance is recorded separately. No cache cleanup or sampler/engine/gate changes.')
    path=out/'jit_isolation.json'
    if path.exists() and json.loads(path.read_text())!=record:raise ValueError('Changed isolated-cache launcher/parent; review before reusing output')
    atomic_json(path,record)
    with (out/'jit_isolation_history.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),arguments=command))+'\n')
    from qspec import sparsespec_build
    original=sparsespec_build.build_environment;saved_argv=sys.argv
    def isolated(*args,**kwargs):return private_environment(original,workspace,*args,**kwargs)
    sparsespec_build.build_environment=isolated;sys.argv=[str(parent),*command[1:]]
    print(json.dumps(dict(status='isolated_jit_launcher',workspace=str(workspace),output=str(out))),flush=True)
    try:runpy.run_path(str(parent),run_name='__main__')
    finally:sparsespec_build.build_environment=original;sys.argv=saved_argv


if __name__=='__main__':main()
