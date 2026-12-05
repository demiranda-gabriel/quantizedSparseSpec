"""CPU-safe planner for matched native graph/async throughput; GPU workers only when submitted."""
from __future__ import annotations
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_check import fingerprint,validate_gate,MODEL
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec_archive.native_throughput import make_plan,summarize


def report(out,plan):
    results=[]
    for u in plan['units']:
        p=out/u['name']/'result.json'
        if p.exists():results.append(json.loads(p.read_text()))
    result=summarize(plan,results);atomic_json(out/'throughput_summary.json',result)
    lines=['# Native graph/async throughput-only variant','',result['label'],'',result['strict_correctness'],'',result['scope'],'',
        f"Completed units:{len(results)}/{len(plan['units'])}",'',
        '| Suite/chunk | Full output tok/s | Pillar output tok/s | Observed ratio |','|---|---:|---:|---:|']
    for p in result['pairs']:
        lines.append(f"| {p['suite']}/{p['chunk']} | {p['full_tokens_per_second']:.3f} | {p['pillar_tokens_per_second']:.3f} | {p['observed_ratio']} |")
    lines+=['','Counts are capped returned output IDs; wall includes initial prefill, variable batch tails and sampler, excludes model load/capture/warmup.',
        'Graph coverage counters are measured after warmup in each unit result. No new correctness or quality gate.','']
    (out/'throughput_summary.md').write_text('\n'.join(lines))
    return result


def terminate(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,default=PROJECT/'results/D/checks')
    p.add_argument('--out',type=Path,default=PROJECT/'results/D/graph_async_throughput')
    p.add_argument('--execution',choices=['graph-async','eager'],default='graph-async')
    p.add_argument('--sampler',choices=['warped','native'],default='warped')
    p.add_argument('--suite',choices=['all','greedy','sampled'],default='all')
    p.add_argument('--mem-fraction',type=float,default=.85,help='Native KV allocation fraction; freeze separately for both full/Pillar')
    p.add_argument('--max-seconds',type=int,default=2700);p.add_argument('--unit');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if not 300<=a.max_seconds<=2800:p.error('max-seconds300..2800')
    started=time.monotonic();parent_path=a.parent.resolve()/'plan.json';parent=json.loads(parent_path.read_text())
    if parent['fingerprint']!=fingerprint({k:v for k,v in parent.items() if k!='fingerprint'}):raise ValueError('Corrupt original plan')
    for name,h in parent['config']['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=h:raise ValueError(f'Changed original native source:{name}')
    cache=PROJECT/'hf_cache/hub'/('models--'+MODEL.replace('/','--'))
    if (cache/'refs/main').read_text().strip()!=parent['config']['model_revision']:raise ValueError('Native cache changed revision')
    relevant=['scripts/benchmark_native_graph.py','scripts/benchmark_native_graph_worker.py','qspec/native_throughput.py',
        'qspec/sparsespec_build.py','qspec/spec.py','qspec/sparsespec_check.py']
    plan=make_plan(parent,parent_path=str(parent_path),execution=a.execution,sampler=a.sampler,suite=a.suite,mem_fraction=a.mem_fraction,
        source_hashes={name:fingerprint((PROJECT/'code'/name).read_text()) for name in relevant})
    if a.unit and a.unit not in {u['name'] for u in plan['units']}:p.error('Unknown --unit')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.throughput.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed variant/source: use fresh out')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run',units=len(plan['units']),execution=a.execution,sampler=a.sampler,out=str(out),gate=state['strict_correctness'])));return
        assert_compute_node();validate_gate(PROJECT/'results/D/sm80')
        env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native');env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0')
        python=PROJECT/'code/envs/sparsespec/.venv/bin/python'
        def interrupted(*ignored):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        for u in plan['units']:
            if a.unit and a.unit!=u['name']:continue
            target=out/u['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<300:atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='retain five-minute setup window'));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(python),str(PROJECT/'code/scripts/benchmark_native_graph_worker.py'),
                    '--plan',str(path),'--unit',u['name'],'--out',str(target)],env=env,cwd=PROJECT/'code/third_party/SparseSpec',
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):
                    terminate(proc);atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='timeout or worker-turnover signal'));return
                except BaseException:
                    terminate(proc);raise
            if code:
                atomic_json(out/'FAILED.json',dict(unit=u['name'],returncode=code));raise RuntimeError(f"Inspect{target/'worker.log'}")
            state=report(out,plan)
        if state['status']=='complete':(out/'DONE').write_text('Throughput units complete; strict correctness FAIL unchanged.\n')
        (out/'FAILED.json').unlink(missing_ok=True);(out/'PAUSED.json').unlink(missing_ok=True)
        print(json.dumps(dict(status=state['status'],completed=len(state['completed_units']))))
if __name__=='__main__':main()
