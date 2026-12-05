"""Approved held-prefix Pillar NORMAL/VERIFY diagnostic; no operational gate."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.w4_overlay import digest


def make_plan():
    from scripts.diagnose_sparse_variability import make_plan as previous_plan
    from qspec_archive.pillar_controls import groups
    previous=previous_plan('teacher')
    scene_path=PROJECT/'coord/reviews/P2_sparse_shared_prefix_scenes_codex.json'
    scenes=json.loads(scene_path.read_text())
    result=dict(native_plan=previous['native_plan'],source_records=previous['source_records'],
        controls=groups(previous['source_records'],scenes,previous['native_plan']['config']['shape']['vocab_size']),
        source_revisions=source_revisions(PROJECT/'code/third_party'),input_hashes=dict(previous['input_hashes']),
        source_hashes=dict(previous['source_hashes']),
        scope='DIAGNOSTIC_ONLY. Held-prefix Pillar target NORMAL9 versus actual VERIFY9; identical physical prefix/tail page mapping, query inputs, heads, phase and neighbours. Snapshot/native gather row checks. No draft generation, timing, changed sampler, barrier, selection or preservation gate.')
    for n in ('scripts/diagnose_pillar_verify.py','scripts/pillar_verify_worker.py','qspec/pillar_controls.py',
              'qspec/real_trace.py','qspec/real_native_sampling.py','qspec/real_sampling.py'):
        result['source_hashes'][n]=digest(PROJECT/'code'/n)
    teacher=PROJECT/'results/P2/prefix_teacher_controls_r1'
    result['teacher_baselines']={probe:str(teacher/(probe+'_repeat0')/'vectors.npz') for probe in {x['probe'] for x in result['controls']}}
    result['input_hashes'].update({p:digest(p) for p in result['teacher_baselines'].values()})
    result['fingerprint']=fp(result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan();path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed Pillar control plan; use fresh output')
        atomic_json(path,plan)
        if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',fingerprint=plan['fingerprint'],groups=len(plan['controls']),forwards=sum(len(x['variants']) for x in plan['controls']))));return
        if (out/'FAILED.json').exists():raise RuntimeError('Pillar control failed; inspect FAILED.json and use a reviewed fresh root')
        if (out/'DONE').exists():print(json.dumps(dict(status='already_complete')));return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        with (out/'worker.log').open('a') as log:
            try:
                subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/pillar_verify_worker.py'),
                    '--plan',str(path),'--out',str(out)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2400)
                if not (out/'DONE').exists():raise RuntimeError('Worker exited without its diagnostic DONE marker')
            except subprocess.TimeoutExpired:
                atomic_json(out/'PAUSED.json',dict(status='paused',fingerprint=plan['fingerprint'],
                    reason='Worker allocation timeout; completed groups retained, resume identical command'))
                print(json.dumps(dict(status='paused')));return
            except Exception as error:
                atomic_json(out/'FAILED.json',dict(status='failed',fingerprint=plan['fingerprint'],
                    error_type=type(error).__name__,error=str(error),returncode=getattr(error,'returncode',None),
                    log=str(out/'worker.log'),resumable=False))
                raise


if __name__=='__main__':main()
