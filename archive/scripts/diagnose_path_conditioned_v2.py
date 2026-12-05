"""Sample live VERIFY state across context strata; descriptive diagnostic only."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec_archive.path_conditioned import strata
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec.w4_overlay import digest


def make_plan(run,arm,journal_policy='all'):
    from scripts.diagnose_path_conditioned import make_plan as original_plan
    from qspec_archive.path_coverage import coverage_spec
    plan=original_plan(run,arm,200);plan.pop('fingerprint');plan.pop('strata')
    records=[json.loads(l) for l in (run/('b8_'+arm)/'records.jsonl').read_text().splitlines() if l]
    if journal_policy!='all' and plan['native_plan']['config']['shape']['num_hidden_layers']!=36:raise ValueError('Selective journal policy authorized for8B only')
    plan.update(steps=400,coverage=coverage_spec(records),journal_policy=journal_policy,
        compression='Lossless NPZ DEFLATE level1; <=3 concurrent CPU KV writers; retired mutable scratch released, immutable evidence kept',
        scope='PATH_CONDITIONED_V2_DIAGNOSTIC_ONLY; new live trajectories, synchronized explicit phase assignment before selected VERIFY; all60 focal observations, companions incidental; repeated NORMAL1 and protected-prefix future-suffix controls; no gate verdict')
    for name in ('qspec/path_coverage.py','qspec/path_conditioned_v2.py','scripts/diagnose_path_conditioned_v2.py','scripts/path_conditioned_v2_worker.py'):
        plan['source_hashes'][name]=digest(PROJECT/'code'/name)
    shape=plan['native_plan']['config']['shape'];plan['KV_bytes_per_token']=shape['num_hidden_layers']*2*shape['num_key_value_heads']*shape['head_dim']*2
    plan['storage']='64GiB hard cap per arm, all lossless raw/CSR rows retained; journal policy='+journal_policy+'; fixed journal seed20261124; explicit INCOMPLETE at budget limit'
    plan['fingerprint']=fp(plan);return plan


def row_stats(data):
    stats={}
    for kind,rows in data.items():
        tv=np.asarray([r['total_variation'] for r in rows]);stats[kind]=dict(rows=len(rows),bitwise_equal_rows=sum(r['bitwise_equal'] for r in rows),
            raw_bitwise_equal_rows=sum(r['raw_bitwise_equal'] for r in rows),TV={name:float(fn(tv)) for name,fn in dict(mean=np.mean,p50=lambda a:np.quantile(a,.5),p95=lambda a:np.quantile(a,.95),p99=lambda a:np.quantile(a,.99),max=np.max).items()})
    return stats


def summarize(plan,out,status=None,reason=None):
    from qspec_archive.path_coverage import Coverage
    cases=[json.loads(p.read_text()) for p in sorted((out/'cases').glob('*/result.json'))]
    progress=json.loads((out/'coverage.json').read_text()) if (out/'coverage.json').exists() else {}
    if progress and progress['fingerprint']!=plan['fingerprint']:raise ValueError('Changed coverage checkpoint')
    coverage=Coverage(plan['coverage'],cases,progress.get('retired',{}));data={};focal={};companions={};unsealed=[]
    attempts={c['attempt'] for c in cases}|{v['attempt'] for v in coverage.retired.values()}
    for attempt in sorted(attempts):
        path=out/f'attempt{attempt}_target_audit.json'
        if not path.exists():unsealed.append(attempt);continue
        proof=json.loads(path.read_text())
        if proof['fingerprint']!=plan['fingerprint'] or not proof['target_weights_unchanged']:raise ValueError('Invalid target-byte audit')
    for c in cases:
        if c['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed coverage cases')
        for r in c['rows']:
            data.setdefault(r['comparison'],[]).append(r)
            (focal if r['request']==c['coverage']['request'] else companions).setdefault(r['comparison'],[]).append(r)
    if status is None and (out/'FAILED.json').exists():
        failure=json.loads((out/'FAILED.json').read_text());status=failure.get('data_status','FAILED');reason=failure.get('error',failure.get('reason'))
    files=[p for p in out.rglob('*') if p.is_file()]
    sizes=dict(total_file_bytes=sum(p.stat().st_size for p in files if '_working' not in p.parts),journal_bytes=sum(p.stat().st_size for p in files if 'kv_journal' in p.parts and '_working' not in p.parts),working_allocated_bytes=sum(p.stat().st_blocks*512 for p in files if '_working' in p.parts))
    complete=coverage.complete and not unsealed and status not in ('INCOMPLETE','FAILED','PAUSED')
    report=dict(status='DIAGNOSTIC_COMPLETE' if complete else status or 'PAUSED',fingerprint=plan['fingerprint'],complete=complete,arm=plan['arm'],sampled_steps=len(cases),coverage=coverage.report(),
        comparisons=row_stats(data),focal_comparisons=row_stats(focal),companion_comparisons=row_stats(companions),
        journal_cases=sum(c['journal_retained'] for c in cases),future_protected_KV_cases=[dict(case=i,**c['future_intervention']['protected_KV']) for i,c in enumerate(cases) if c['coverage']['controls']],
        actual_size=sizes,unsealed_attempts=unsealed,reason=reason,scope=plan['scope'],storage=plan['storage'],gate_verdict=None)
    atomic_json(out/'result.json',report)
    if complete:(out/'DONE').write_text('Coverage diagnostic complete; unreached context milestones explicit; no gate verdict.\n')
    else:(out/'DONE').unlink(missing_ok=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--arm',choices=['bf16_sparse','w4_sparse'],required=True)
    p.add_argument('--journal-policy',choices=['all','inequality-plus-10pct'],default='all');p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true');p.add_argument('--max-seconds',type=int,default=2700);a=p.parse_args()
    if not 300<=a.max_seconds<=2800:p.error('Require300..2800seconds')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.path.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a.run.resolve(),a.arm,a.journal_policy);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed path diagnostic sources/settings; use fresh output')
        atomic_json(path,plan)
        (out/'README.md').write_text(plan['scope']+'\n'+plan['storage']+'\n'+plan['compression']+'\nJournal policy: all cases, or ALL probability-unequal cases plus hash-seeded10% of the rest; extra repeat/future counterexamples retained. Full raw/CSR always kept.\nTarget400 focal cases; original companions labelled incidental, <=6 applies to focal scored cases. Source-derived milestones may remain explicitly unreached after live EOS; all60 scored observations must contribute and retire.\n'+'# Local diagnostic evidence\n\nkv_journal/ is LOCAL-ONLY, REGENERABLE actual KV evidence. Do not commit or back it up.\nImmutable state manifests/patches reconstruct every saved state; _working/ is disposable mmap scratch.\nAll raw/probability rows are retained.64GiB per-arm data/working budget; budget exhaustion is explicitly INCOMPLETE.\nThis is a live new diagnostic trajectory and has NO gate verdict.1.7B first;8B uses the approved separate cap4096/k4 design.\n')
        if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',fingerprint=plan['fingerprint'],coverage=plan['coverage'],storage_GiB=64,target_steps=400,KV_bytes_per_token=plan['KV_bytes_per_token'])));return
        if (out/'FAILED.json').exists():raise RuntimeError('Path diagnostic failed/incomplete; inspect FAILED.json')
        if summarize(plan,out)['complete']:return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        attempts=out/'attempts.jsonl';attempt=len(attempts.read_text().splitlines()) if attempts.exists() else 0
        with attempts.open('a') as f:f.write(json.dumps(dict(attempt=attempt))+'\n')
        (out/'PAUSED.json').unlink(missing_ok=True)
        with (out/'worker.log').open('a') as log:
            try:
                subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/path_conditioned_v2_worker.py'),
                    '--plan',str(path),'--out',str(out),'--attempt',str(attempt),'--max-seconds',str(a.max_seconds-60)],
                    env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=a.max_seconds-15)
            except subprocess.TimeoutExpired:
                atomic_json(out/'PAUSED.json',dict(reason='Allocation timeout; retained completed live cases'));summarize(plan,out);return
            except Exception as error:
                atomic_json(out/'FAILED.json',dict(error_type=type(error).__name__,error=str(error),returncode=getattr(error,'returncode',None),log=str(out/'worker.log')));raise
        if not (out/'DONE').exists() and not (out/'PAUSED.json').exists() and not (out/'FAILED.json').exists():
            atomic_json(out/'FAILED.json',dict(error='Worker exited without diagnostic completion/pause'));raise RuntimeError('Missing diagnostic completion marker')
        print(json.dumps(summarize(plan,out)))


if __name__=='__main__':main()
