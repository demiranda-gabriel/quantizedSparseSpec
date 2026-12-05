"""Resumable short GPU replays for D2 greedy divergences; CPU-safe --dry-run."""
from __future__ import annotations
import argparse,copy,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_check import fingerprint,validate_gate
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec_archive.greedy_diagnostic import compare_records


def report(out,plan):
    import numpy as np
    found={};complete=[]
    for unit in plan['units']:
        p=out/unit['name']/'result.json'
        if not p.exists():continue
        result=json.loads(p.read_text())
        if result['fingerprint']!=plan['fingerprint']:raise ValueError('Incompatible diagnostic unit')
        complete.append(unit['name'])
        arrays=np.load(p.parent/'logits.npz')
        for pid,r in result['records'].items():
            found[(unit['kind'],pid)]=(r,arrays[result['vector_keys'][pid]] if pid in result['vector_keys'] else None)
    cases=[]
    for pid,g in sorted(plan['goals'].items()):
        if ('full_original',pid) not in found or ('pillar_original',pid) not in found:continue
        f,fv=found[('full_original',pid)];s,sv=found[('pillar_original',pid)];c,cv=found.get(('full_single',pid),(None,None))
        case=compare_records(f,s,fv,sv,c,cv);case.update(problem_id=pid,index=g['index']);cases.append(case)
    repeats=[]
    for (kind,pid),(r,v) in found.items():
        if kind=='full_repeat' and ('full_original',pid) in found:
            from qspec_archive.greedy_diagnostic import delta
            base,bv=found[('full_original',pid)]
            repeats.append(dict(problem_id=pid,record=r,delta=delta(bv,v) if bv is not None and v is not None else None))
    result=dict(status='complete' if len(complete)==len(plan['units']) else 'pending',
        completed_units=complete,expected_units=len(plan['units']),cases=cases,full_repeat=repeats,
        gate='Original strict greedy parity remains FAIL; diagnosis does not waive mismatches',
        near_tie_definition='Evidence triage only: margins <=2*max(.01,actual top-logit ULP); not an acceptance threshold')
    atomic_json(out/'diagnosis.json',result)
    lines=['# Native greedy diagnosis','',result['gate'],'',f"Completed units:{len(complete)}/{len(plan['units'])}",'',
        '| Problem | First divergence | Full margin | Pillar margin | Max logit delta | Classification |',
        '|---|---:|---:|---:|---:|---|']
    for c in cases:
        lines.append(f"| {c['problem_id']} | {c['index']} | {c['full'].get('top2_margin','?')} | {c['sparse'].get('top2_margin','?')} | {c.get('logit_delta',{}).get('max_abs','?')} | {c['classification']} |")
    (out/'diagnosis.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checks',type=Path,default=PROJECT/'results/D/checks')
    ap.add_argument('--out',type=Path,default=PROJECT/'results/D/greedy_diagnosis')
    ap.add_argument('--max-seconds',type=int,default=2700);ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--unit');a=ap.parse_args()
    if not 60<=a.max_seconds<=2800:ap.error('max-seconds60..2800')
    start=time.monotonic();original=json.loads((a.checks/'plan.json').read_text())
    summary=json.loads((a.checks/'summary.json').read_text());mismatches=summary['greedy_parity']['mismatches']
    if not mismatches:raise ValueError('No greedy mismatch to diagnose')
    raw={};source_units={}
    for unit in original['units']:
        if unit['suite']!='greedy':continue
        result=json.loads((a.checks/unit['name']/'result.json').read_text())
        for r in result['records']:
            raw[(unit['mode'],r['problem_id'])]=r['raw_output_token_ids']
            source_units[(unit['mode'],r['problem_id'])]=unit
    goals={}
    for m in mismatches:
        pid=m['problem_id'];i=m['first_mismatch'];f=raw[('full',pid)];s=raw[('pillar',pid)]
        if i>=min(len(f),len(s)):continue # terminal/length-only problems need a different diagnostic
        assert f[:i]==s[:i]
        goals[pid]=dict(index=i,prefix=f[:i],full_token=f[i],sparse_token=s[i])
    units=[]
    for u in original['units']:
        if u['suite']!='greedy':continue
        ids=[item['problem_id'] for item in u['inputs']]
        if not all(pid in goals for pid in ids):raise ValueError('Original batch contains a non-interior mismatch; keep batch intact with an extended diagnostic')
        gs={pid:dict(goals[pid],expected_token=goals[pid]['full_token' if u['mode']=='full' else 'sparse_token']) for pid in ids}
        units.append(dict(name=u['name'],kind=u['mode']+'_original',native_unit=u,goals=gs))
    ordered=sorted(goals,key=lambda p:goals[p]['index']);selected=list(dict.fromkeys([ordered[0],ordered[len(ordered)//2],ordered[-1]]))
    for j,pid in enumerate(selected):
        u=copy.deepcopy(source_units[('full',pid)]);u['inputs']=[item for item in u['inputs'] if item['problem_id']==pid]
        units.append(dict(name=f'full_single_{j}',kind='full_single',native_unit=u,
            goals={pid:dict(goals[pid],expected_token=goals[pid]['full_token'])},force_full_reference=True))
    u=copy.deepcopy(next(u for u in units if u['kind']=='full_original'))
    u.update(name='full_repeat_00',kind='full_repeat');units.append(u)
    relevant=['scripts/diagnose_native_greedy.py','scripts/diagnose_native_greedy_worker.py','qspec/greedy_diagnostic.py',
              'scripts/sparsespec_check_worker.py','qspec/spec.py','qspec/sparsespec_build.py']
    plan=dict(original_plan=str((a.checks/'plan.json').resolve()),original_plan_fingerprint=original['fingerprint'],
        goals=goals,units=units,source_hashes={p:fingerprint((PROJECT/'code'/p).read_text()) for p in relevant})
    plan['fingerprint']=fingerprint(plan)
    if a.unit and a.unit not in {u['name'] for u in units}:ap.error('Unknown --unit')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.diagnostic.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed diagnostic settings/source: use fresh out')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run',units=len(units),mismatches=len(goals),max_index=max(g['index'] for g in goals.values()),out=str(out))));return
        assert_compute_node();validate_gate(PROJECT/'results/D/sm80')
        env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native');env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1')
        python=PROJECT/'code/envs/sparsespec/.venv/bin/python'
        for unit in units:
            if a.unit and a.unit!=unit['name']:continue
            target=out/unit['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-start)-15
            if remaining<30:atomic_json(out/'PAUSED.json',dict(unit=unit['name']));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(python),str(PROJECT/'code/scripts/diagnose_native_greedy_worker.py'),
                    '--plan',str(path),'--unit',unit['name'],'--out',str(target)],env=env,
                    cwd=PROJECT/'code/third_party/SparseSpec',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    atomic_json(out/'PAUSED.json',dict(unit=unit['name']));return
            if code:
                atomic_json(out/'FAILED.json',dict(unit=unit['name'],returncode=code));raise RuntimeError(f"Inspect{target/'worker.log'}")
            state=report(out,plan)
        if state['status']=='complete':(out/'DONE').write_text('Diagnostic complete; original correctness gate unchanged.\n')
        (out/'FAILED.json').unlink(missing_ok=True);(out/'PAUSED.json').unlink(missing_ok=True)
        print(json.dumps(dict(status=state['status'],cases=len(state['cases']))))
if __name__=='__main__':main()
