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


SOURCE=Path(__file__).resolve().parents[1]


def make_plan(run,arm,steps,optimized=False):
    source=json.loads((run/'plan.json').read_text());cfg=source['config']
    switching=cfg.get('budget_policy')=='alternate_5_20_by_request_round'
    batch=4 if switching else 8
    name=f'b{batch}_{arm}'
    if fp({k:v for k,v in source.items() if k!='fingerprint'})!=source['fingerprint']:raise ValueError('Corrupt diagnostic source')
    result=json.loads((run/name/'result.json').read_text())
    if result['status']!='measured' or result['fingerprint']!=source['fingerprint'] or result['unit']['mode']!='pillar':raise ValueError('Require completed native sparse B8 source')
    if result['unit']['batch']!=batch or result['unit']['arm']!=arm:raise ValueError('Wrong source arm')
    rows=[json.loads(l) for l in (run/name/'iterations.jsonl').read_text().splitlines() if l]
    workload=json.loads(Path(cfg['workload_path']).read_text())
    if digest(cfg['workload_path'])!=cfg['workload_sha256']:raise ValueError('Changed diagnostic workload')
    code=['scripts/diagnose_path_conditioned.py','scripts/path_conditioned_worker.py','qspec/path_conditioned.py','qspec/path_state.py',
        'qspec/native_gate2.py','qspec/native_preservation.py','qspec/real_modes.py','qspec/real_modes_sampling.py','qspec/fast_warp.py','qspec/real_modes_selection.py',
        'qspec/real_profile.py','qspec/real_selection.py','qspec/real_sampling.py','qspec/real_trace.py','qspec/real_workload.py','qspec/spec.py','qspec/w4_manifest_versions.py']
    files=[run/'plan.json',run/name/'result.json',run/name/'records.jsonl',run/name/'iterations.jsonl',run/name/'rounds.jsonl',Path(cfg['workload_path'])]
    cap=cfg['diagnostic_cap'] or workload['sampling']['max_new_tokens']
    plan=dict(native_plan=source,source_result=result,source_run=str(run),arm=arm,steps=steps,strata=strata(rows,result['unit']['k'],steps),
        storage_bytes=64*1024**3,state_capacity=max(len(e['prompt_token_ids']) for e in workload['entries'])+cap+result['unit']['k']+2,
        source_hashes={n:digest(PROJECT/'code'/n) for n in code},input_hashes={str(p):digest(p) for p in files},
        scope='PATH_CONDITIONED_DIAGNOSTIC_ONLY; live new trajectory, not seeded replay of source outputs; matched NORMAL(k+1) and NORMAL1 on actual held target KV, no probability threshold or gate verdict',
        storage='Full lossless probability rows/raw BF16 vectors and reconstructible KV deltas; local-only/regenerable; 64GiB data+working high-water budget per arm; explicit INCOMPLETE at limit')
    if optimized:
        flags=dict(stage_rows=True,parallel_cdf=True,fold_stall=True)
        if (source.get('overhead')!=flags or cfg['timing_only'] or cfg['model']!='Qwen/Qwen3-8B'
                or cfg['k']!=4 or cfg['diagnostic_cap'] not in (4096,8192) or arm not in ('w4_sparse','w4_full')
                or result['configuration']!=cfg or result['unit'] not in source['units']
                or not result['target_weights_unchanged'] or result['integration_gate']['status']!='PASS'
                or result['q_sentinel']['status']!='PASS' or result['trace_rows']!=result['output_tokens']
                or result['completed_scored']!=len(workload['entries']) or not (run/'DONE').is_file()):
            raise ValueError('Require a completed, instrumented optimized Qwen3-8B W4 source')
        if arm=='w4_full' and (result['draft_attention']['draft_attention']!='full_kv_indices' or result['selection_checks']):
            raise ValueError('Source full-attention identity differs')
        plan.update(overhead=flags,journal_steps=1,storage_bytes=19_000_000_000,
                    storage='19 GB ceiling per cap and arm, including scratch. Retain immutable KV for the first step and raw logits and exact probability supports for every sampled step.')
        code+=['qspec/full_draft_cache.py','qspec/overhead_cdf.py','qspec/overhead_rows.py']
        plan['source_hashes']={n:digest(SOURCE/n) for n in code}
    elif arm=='w4_full' or any(source.get('overhead',{}).values()):
        raise ValueError('Use --optimized for an optimized source or full-attention W4')
    plan['fingerprint']=fp(plan);return plan


def summarize(plan,out,status=None,reason=None):
    cases=[json.loads(p.read_text()) for p in sorted((out/'cases').glob('*/result.json'))];counts=[0]*len(plan['strata']['quotas']);data={}
    for c in cases:
        if c['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed diagnostic cases')
        counts[c['stratum']]+=1
        for row in c['rows']:data.setdefault(row['comparison'],[]).append(row)
    stats={}
    for kind,rows in data.items():
        tv=np.asarray([r['total_variation'] for r in rows]);err=np.asarray([r['max_probability_error'] for r in rows])
        stats[kind]=dict(rows=len(rows),bitwise_equal_rows=sum(r['bitwise_equal'] for r in rows),bitwise_equal_fraction=sum(r['bitwise_equal'] for r in rows)/len(rows),
            raw_bitwise_equal_fraction=sum(r['raw_bitwise_equal'] for r in rows)/len(rows),non_equal_rows=sum(not r['bitwise_equal'] for r in rows),
            TV=dict(mean=float(tv.mean()),p50=float(np.quantile(tv,.5)),p90=float(np.quantile(tv,.9)),p95=float(np.quantile(tv,.95)),p99=float(np.quantile(tv,.99)),max=float(tv.max())),
            max_probability_error=float(err.max()))
    if status is None and (out/'FAILED.json').exists():
        failure=json.loads((out/'FAILED.json').read_text());status=failure.get('data_status','FAILED');reason=failure.get('error',failure.get('reason'))
    files=[p for p in out.rglob('*') if p.is_file()]
    sizes=dict(total_file_bytes=sum(p.stat().st_size for p in files if '_working' not in p.parts),
        journal_bytes=sum(p.stat().st_size for p in files if 'kv_journal' in p.parts and '_working' not in p.parts),
        working_allocated_bytes=sum(p.stat().st_blocks*512 for p in files if '_working' in p.parts))
    unsealed=[]
    for attempt in sorted({c['attempt'] for c in cases}):
        path=out/f'attempt{attempt}_target_audit.json'
        if not path.exists():unsealed.append(attempt);continue
        proof=json.loads(path.read_text())
        if proof['fingerprint']!=plan['fingerprint'] or not proof['target_weights_unchanged']:raise ValueError('Invalid target-byte audit')
    complete=counts==plan['strata']['quotas'] and not unsealed and status not in ('INCOMPLETE','FAILED','PAUSED')
    report=dict(status='DIAGNOSTIC_COMPLETE' if complete else status or 'PAUSED',
        fingerprint=plan['fingerprint'],complete=complete,arm=plan['arm'],sampled_steps=len(cases),strata_counts=counts,quotas=plan['strata']['quotas'],
        comparisons=stats,reason=reason,unsealed_attempts=unsealed,scope=plan['scope'],storage=plan['storage'],actual_size=sizes,gate_verdict=None)
    atomic_json(out/'result.json',report)
    if complete:(out/'DONE').write_text('Live path diagnostic complete; no gate verdict.\n')
    else:(out/'DONE').unlink(missing_ok=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--arm',choices=['bf16_sparse','w4_sparse','w4_full'],required=True)
    p.add_argument('--optimized',action='store_true')
    p.add_argument('--steps',type=int,default=200);p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true');p.add_argument('--max-seconds',type=int,default=2700);a=p.parse_args()
    if a.steps<(4 if a.optimized else 200) or not 300<=a.max_seconds<=2800:p.error('Invalid sample size or time budget')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.path.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a.run.resolve(),a.arm,a.steps,a.optimized);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed path diagnostic sources/settings; use fresh output')
        atomic_json(path,plan)
        if a.optimized:(out/'README.md').write_text(plan['scope']+'\n'+plan['storage']+'\n')
        else:(out/'README.md').write_text('# Local diagnostic evidence\n\nkv_journal/ is LOCAL-ONLY, REGENERABLE actual KV evidence. Do not commit or back it up.\nImmutable state manifests/patches reconstruct every saved state; _working/ is disposable mmap scratch.\nAll raw/probability rows are retained.64GiB per-arm data/working budget; budget exhaustion is explicitly INCOMPLETE.\nThis is a live new diagnostic trajectory and has NO gate verdict.8B scaling requires review of1.7B size/results first.\n')
        if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',fingerprint=plan['fingerprint'],strata=plan['strata'],storage_bytes=plan['storage_bytes'],steps=a.steps)));return
        if (out/'FAILED.json').exists():raise RuntimeError('Path diagnostic failed/incomplete; inspect FAILED.json')
        if summarize(plan,out)['complete']:return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(SOURCE if a.optimized else PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        attempts=out/'attempts.jsonl';attempt=len(attempts.read_text().splitlines()) if attempts.exists() else 0
        with attempts.open('a') as f:f.write(json.dumps(dict(attempt=attempt))+'\n')
        (out/'PAUSED.json').unlink(missing_ok=True)
        with (out/'worker.log').open('a') as log:
            try:
                subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str((SOURCE if a.optimized else PROJECT/'code')/'scripts/path_conditioned_worker.py'),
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
