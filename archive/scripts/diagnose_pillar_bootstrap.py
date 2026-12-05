"""Bootstrap executor/peer/chunk/phase and held-prefix swap controls; diagnostic only."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.w4_overlay import digest


def make_plan():
    from qspec_archive.bootstrap_factors import factor_specs
    root=PROJECT/'results/P2/pillar_verify_controls_r3';base=json.loads((root/'plan.json').read_text())
    if fp({k:v for k,v in base.items() if k!='fingerprint'})!=base['fingerprint'] or not (root/'DONE').exists():raise ValueError('Missing/corrupt completed r3 baseline')
    plan={k:v for k,v in base.items() if k not in ('fingerprint','controls','source_hashes','input_hashes','scope')}
    plan.update(controls=factor_specs(base,root),source_hashes=dict(base['source_hashes']),input_hashes=dict(base['input_hashes']),
        baseline_plan_fingerprint=base['fingerprint'],
        scope='DIAGNOSTIC bootstrap factors: two fix2 layouts, executor-only, phase-fixed 16/32 chunk x peer-content rotation, and own-KV swap from fix1. Canonical final companion KV and source query layout fixed. No preservation gate or sampler change.')
    for name in ('qspec/bootstrap_factors.py','scripts/diagnose_pillar_bootstrap.py','scripts/pillar_bootstrap_worker.py'):
        plan['source_hashes'][name]=digest(PROJECT/'code'/name)
    paths=[root/'plan.json',root/'result.json']
    for s in base['controls']:paths.extend([root/s['key']/'result.json',root/s['key']/'held_prefix.npz'])
    plan['input_hashes'].update({str(p):digest(p) for p in paths})
    if plan['source_revisions']!=source_revisions(PROJECT/'code/third_party'):raise ValueError('Changed native revisions')
    plan['fingerprint']=fp(plan);return plan


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan();path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed bootstrap-factor plan; use fresh output')
        atomic_json(path,plan)
        if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',fingerprint=plan['fingerprint'],groups=len(plan['controls']),forwards=sum(len(s['variants']) for s in plan['controls']))));return
        if (out/'FAILED.json').exists():raise RuntimeError('Bootstrap factors failed; inspect FAILED.json')
        if (out/'DONE').exists():print(json.dumps(dict(status='already_complete')));return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        with (out/'worker.log').open('a') as log:
            try:
                subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/pillar_bootstrap_worker.py'),
                    '--plan',str(path),'--out',str(out)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2400)
                if not (out/'DONE').exists():raise RuntimeError('Worker exited without DONE')
            except subprocess.TimeoutExpired:
                atomic_json(out/'PAUSED.json',dict(status='paused',fingerprint=plan['fingerprint'],reason='Timeout; resume identical command, completed groups retained'))
                print(json.dumps(dict(status='paused')));return
            except Exception as error:
                atomic_json(out/'FAILED.json',dict(status='failed',fingerprint=plan['fingerprint'],error_type=type(error).__name__,
                    error=str(error),returncode=getattr(error,'returncode',None),log=str(out/'worker.log'),resumable=False));raise


if __name__=='__main__':main()
