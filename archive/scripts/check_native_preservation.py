"""Exact frozen Gate2 V1 procedure; FAIL is a completed measurement, not a worker crash."""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec_archive.native_gate2 import POLICY,POLICY_FP,check_policy,source_paths,block_specs
from qspec.real_workload import fp
from qspec.w4_overlay import digest
from qspec.sparsespec_build import assert_compute_node,build_environment


def make_plan(run,out):
    native=json.loads((run/'plan.json').read_text());cfg=native['config']
    decision=PROJECT/'coord/decisions/NATIVE_FULL_PREFIX_TV_V1.json';check_policy(json.loads(decision.read_text()))
    if fp({k:v for k,v in native.items() if k!='fingerprint'})!=native['fingerprint']:raise ValueError('Corrupt source plan')
    workload=json.loads(Path(cfg['workload_path']).read_text());units=[];inputs={str(run/'plan.json'):digest(run/'plan.json'),str(decision):digest(decision)}
    if digest(cfg['workload_path'])!=cfg['workload_sha256']:raise ValueError('Changed source workload')
    inputs[cfg['workload_path']]=cfg['workload_sha256']
    for arm in ('bf16_full','bf16_sparse','w4_sparse'):
        name='b8_'+arm;source=run/name;r=json.loads((source/'result.json').read_text())
        if r['status']!='measured' or r['fingerprint']!=native['fingerprint'] or r['configuration']!=cfg or r['unit'] not in native['units']:
            raise ValueError('Require completed matched instrumented source arm')
        if r['trace_rows']!=r['output_tokens'] or cfg.get('timing_only',False):raise ValueError('Gate2 needs all source target supports; timing-only is insufficient')
        records=[json.loads(l) for l in (source/'records.jsonl').read_text().splitlines() if l]
        if digest(source/'records.jsonl')!=r['records_sha256'] or sum(len(x['output_ids']) for x in records)!=r['output_tokens']:
            raise ValueError('Changed/incomplete source token ledger')
        for row in records:
            if digest(row['target_support_file'])!=row['target_support_sha256']:raise ValueError('Changed source support')
            inputs[row['target_support_file']]=row['target_support_sha256']
        hf=run/'exactness'/name;hf_report=json.loads((hf/'result.json').read_text());hf_plan=json.loads((hf/'plan.json').read_text())
        if fp({k:v for k,v in hf_plan.items() if k!='fingerprint'})!=hf_plan['fingerprint']:raise ValueError('Corrupt independent HF plan')
        if hf_report['fingerprint']!=hf_plan['fingerprint'] or hf_plan['native_plan_fingerprint']!=native['fingerprint'] or hf_plan['native_result_sha256']!=digest(source/'result.json'):
            raise ValueError('Independent HF report is not for this source arm')
        if hf_report['checked_tokens']!=r['output_tokens'] or hf_report['status'] not in ('PASS','FAIL'):raise ValueError('Incomplete independent HF report')
        iterations=[json.loads(l) for l in (source/'iterations.jsonl').read_text().splitlines() if l]
        rounds=[json.loads(l) for l in (source/'rounds.jsonl').read_text().splitlines() if l]
        paths=source_paths(records,iterations,rounds,workload['entries'],r['unit'],cfg)
        payload=dict(records=records,source_paths=paths,blocks=block_specs(records));file=out/(name+'_inputs.json')
        if file.exists() and json.loads(file.read_text())!=payload:raise ValueError('Changed derived source paths; use fresh output')
        if not file.exists():atomic_json(file,payload)
        for path in (source/'result.json',source/'records.jsonl',source/'iterations.jsonl',source/'rounds.jsonl',hf/'plan.json',hf/'result.json',file):inputs[str(path)]=digest(path)
        units.append(dict(name=name,source_result=r,payload=str(file),hf_report=hf_report,hf_report_path=str(hf/'result.json'),
            blocks=len(payload['blocks']),expected_tokens=r['output_tokens']))
    names=['scripts/check_native_preservation.py','scripts/native_preservation_worker.py','qspec/native_gate2.py','qspec/native_gate2_reference.py',
        'qspec/native_preservation.py','qspec/real_trace.py','qspec/spec.py','qspec/real_exactness.py','qspec/w4_manifest_versions.py']
    plan=dict(policy=POLICY,policy_fingerprint=POLICY_FP,native_plan=native,units=units,input_hashes=inputs,
        source_hashes={n:digest(PROJECT/'code'/n) for n in names},
        implementation_details=dict(initial_phase=0,phase_clock='Natural continuous forward-count parity, recorded per block; preserved on resume',
            row_evidence='Every scored row records source and reference executor/bank/M/phase plus lossless supports'),
        scope='Same-engine preservation under frozen V1. Independent HF gate retained separately; no path override, percentile waiver or threshold adjustment.')
    plan['fingerprint']=fp(plan);return plan


def summarize(plan,out):
    reports=[]
    for u in plan['units']:
        path=out/u['name']/'result.json'
        if path.exists():
            r=json.loads(path.read_text())
            if r['fingerprint']!=plan['fingerprint'] or r['checked_tokens']!=u['expected_tokens']:raise ValueError('Mixed/incomplete Gate2 unit')
            reports.append(r)
    complete=len(reports)==3;baseline=next((r for r in reports if r['unit']=='b8_bf16_full'),None)
    passed=complete and all(r['status']=='PASS' for r in reports)
    report=dict(status=('PASS' if passed else 'FAIL') if complete else 'PENDING',fingerprint=plan['fingerprint'],policy=POLICY,policy_fingerprint=POLICY_FP,
        complete=complete,arms=reports,full_baseline_status=baseline['status'] if baseline else 'PENDING',
        baseline_failure_interpretation='Engine execution/query-shape sensitivity; blocks preservation PASS; no automatic adjustment',
        hf_gate={u['name']:dict(status=u['hf_report']['status'],path=u['hf_report_path'],checked_tokens=u['hf_report']['checked_tokens']) for u in plan['units']},scope=plan['scope'])
    atomic_json(out/'result.json',report)
    if complete:(out/'DONE').write_text('V1 measurement complete; outcome '+report['status']+'. Independent HF outcome retained.\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--unit',choices=['b8_bf16_full','b8_bf16_sparse','b8_w4_sparse']);p.add_argument('--dry-run',action='store_true');p.add_argument('--max-seconds',type=int,default=2700);a=p.parse_args()
    if not 300<=a.max_seconds<=2800:p.error('max-seconds must be300..2800')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with (out/'.gate2.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a.run.resolve(),out);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed Gate2 plan/source; use fresh output')
        atomic_json(path,plan)
        if a.dry_run:print(json.dumps(dict(status='CPU_PLAN_ONLY',fingerprint=plan['fingerprint'],policy_fingerprint=POLICY_FP,units=len(plan['units']),tokens=sum(u['expected_tokens'] for u in plan['units']))));return
        if (out/'FAILED.json').exists():raise RuntimeError('Gate2 worker failed; inspect FAILED.json')
        if summarize(plan,out)['complete']:return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['native_plan']['config']['overlay_path'],str(PROJECT/'code'),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0',CUDA_LAUNCH_BLOCKING='0')
        for u in plan['units']:
            if a.unit and a.unit!=u['name']:continue
            target=out/u['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<300:atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='Setup budget exhausted'));break
            (target/'PAUSED.json').unlink(missing_ok=True)
            with (target/'worker.log').open('a') as log:
                try:
                    subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(PROJECT/'code/scripts/native_preservation_worker.py'),
                        '--plan',str(path),'--unit',u['name'],'--out',str(target),'--max-seconds',str(int(remaining)-30)],
                        env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
                except subprocess.TimeoutExpired:
                    atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='Timeout; resume completed blocks'));break
                except Exception as error:
                    atomic_json(out/'FAILED.json',dict(unit=u['name'],error_type=type(error).__name__,error=str(error),returncode=getattr(error,'returncode',None),log=str(target/'worker.log')));raise
            if not (target/'result.json').exists():
                if not (target/'PAUSED.json').exists():
                    atomic_json(out/'FAILED.json',dict(unit=u['name'],error='Worker exited without result or explicit PAUSED checkpoint',returncode=0));raise RuntimeError('Gate2 worker exited without a measurement/checkpoint')
                atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='Worker paused between blocks'));break
        print(json.dumps({k:v for k,v in summarize(plan,out).items() if k not in ('arms','policy')}))


if __name__=='__main__':main()
