"""Resumable CPU-safe planner/controller for D2 native phase profiles (GPU-only workers)."""
from __future__ import annotations
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.data import read_manifest
from qspec.runio import read_jsonl_tolerant,file_fingerprint
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.sparsespec_check import MODEL,fingerprint,validate_gate
from qspec.native_phases import summarize


def report(out,plan):
    results=[]
    for u in plan['units']:
        path=out/u['name']/'result.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        if r['fingerprint']!=plan['fingerprint'] or r['unit']!=u:raise ValueError('Incompatible completed profile unit')
        results.append(r)
    result=summarize(results,width=plan['config']['context_band_width'],min_samples=plan['config']['min_samples'])
    result.update(completed_units=len(results),expected_units=len(plan['units']),
        status='complete' if len(results)==len(plan['units']) else 'pending',configuration=plan['config'])
    atomic_json(out/'profile_summary.json',result)
    lines=['# Native phase profile','',result['label'],'',result['score_accounting'],'',
           f"Completed units: {len(results)}/{len(plan['units'])}",'',
           '| Batch | Actual context band | Target samples | Valid sparse cycles | Status | c / v(includes score) / o |',
           '|---:|---|---:|---:|---|---|']
    for r in result['groups']:
        c=r['ledger'];value=f"{c['c']:.3f} / {c['v_including_score']:.3f} / {c['o_other']:.3f}" if c else 'unavailable'
        lines.append(f"| {r['batch']} | {r['context_band']} | {r['target_step_ms']['n']} | {r['sparse_metrics']['cycle_ms']['n']} | {r['status']} | {value} |")
    lines+=['','Parent wall times synchronize each phase, so they include serialization/instrument overhead. Nested CUDA spans are diagnostic subsets, not additive costs.',
            'No combined-W4 costs, correctness sign-off, production-overlap estimate or GO decision follows from this profile.','']
    (out/'profile_summary.md').write_text('\n'.join(lines))
    if result['status']=='complete':(out/'DONE').write_text('Profile units finished; inspect per-band valid counts/status.\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--traces',type=Path,default=PROJECT/'results/A/pilot_vllm_bf16')
    ap.add_argument('--out',type=Path,default=PROJECT/'results/D/phases')
    ap.add_argument('--d1',type=Path,default=PROJECT/'results/D/sm80')
    ap.add_argument('--contexts',default='1024,4096,8192,16384')
    ap.add_argument('--batches',default='1,8')
    ap.add_argument('--max-new-tokens',type=int,default=512)
    ap.add_argument('--context-band-width',type=int,default=256)
    ap.add_argument('--min-samples',type=int,default=20)
    ap.add_argument('--max-seconds',type=int,default=2700)
    ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--unit');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    contexts=sorted(set(map(int,a.contexts.split(','))));batches=sorted(set(map(int,a.batches.split(','))))
    if not set(batches)<={1,8} or min(contexts)<1 or a.max_new_tokens<32 or a.min_samples<20 or a.context_band_width<1:
        ap.error('batches1/8; positive contexts/band width; cap>=32; at least20 valid samples required')
    if not 60<=a.max_seconds<=2800:ap.error('max-seconds60..2800')
    started=time.monotonic();manifest=read_manifest();rev=manifest['models'][MODEL]['revision']
    cache=PROJECT/'hf_cache/hub'/('models--'+MODEL.replace('/','--'))
    if (cache/'refs/main').read_text().strip()!=rev:raise ValueError('Native main cache is not pinned')
    generation=json.loads((cache/'snapshots'/rev/'generation_config.json').read_text());eos=generation['eos_token_id']
    if isinstance(eos,int):eos=[eos]
    if not (a.traces/'DONE').exists():raise ValueError('Phase profile requires a completed immutable BF16 source')
    parent=json.loads((a.traces/'config.json').read_text())['experiment']
    if (parent['model'],parent['model_revision'],parent['quant'])!=(MODEL,rev,'bf16'):raise ValueError('Incompatible source')
    toks,_=read_jsonl_tolerant(a.traces/'tokens.jsonl');recs,_=read_jsonl_tolerant(a.traces/'records.jsonl')
    key=lambda r:(r['problem_id'],r['dataset'],r['sample_idx'],r['quant'])
    committed={key(r) for r in recs};candidates=[]
    for t in sorted(toks,key=key):
        n=max(contexts)-len(t['prompt_token_ids'])
        if key(t) in committed and t['quant']=='bf16' and 0<n<=len(t['output_token_ids']) and not any(x in eos for x in t['output_token_ids'][:n]):
            candidates.append(t)
    if len(candidates)<max(batches):raise ValueError(f'Only{len(candidates)} eligible nonterminal prefixes at L{max(contexts)}; need{max(batches)} (lower --contexts if necessary)')
    cfg=dict(model=MODEL,revision=rev,sources=source_revisions(PROJECT/'code/third_party'),d1=str(a.d1.resolve()),
        cap=a.max_new_tokens,k=8,budget=.05,temperature=.6,top_k=20,top_p=.95,eos_ids=eos,prefill_chunk_size=32,
        seed=a.seed,context_band_width=a.context_band_width,min_samples=a.min_samples,
        parent_config_fingerprint=file_fingerprint(a.traces/'config.json'),
        scheduler='native naive phases; repeat native oracle admission until initial batch full',cuda_graph=False,
        cost_partition='draft iterations c; verification model forward v INCLUDING score; remaining verify iteration o',
        source_hashes={p:fingerprint((PROJECT/'code'/p).read_text()) for p in
            ['scripts/profile_sparsespec.py','scripts/profile_sparsespec_worker.py','qspec/native_phases.py',
             'qspec/sparsespec_build.py','qspec/spec.py','qspec/sparsespec_check.py']})
    units=[]
    for b in batches:
        for L in contexts:
            inputs=[]
            for t in candidates[:b]:
                n=L-len(t['prompt_token_ids'])
                if n<0:raise ValueError('Requested context shorter than native prompt')
                ids=t['prompt_token_ids']+t['output_token_ids'][:n]
                assert len(ids)==L
                inputs.append(dict(problem_id=t['problem_id'],dataset=t['dataset'],sample_idx=t['sample_idx'],prompt_token_ids=ids))
            for mode in ('full','pillar'):
                units.append(dict(name=f'b{b}_L{L}_{mode}',batch=b,context=L,mode=mode,inputs=inputs,seed=a.seed+L+b))
    if a.unit and a.unit not in {u['name'] for u in units}:ap.error('Unknown --unit')
    plan=dict(config=cfg,units=units);plan['fingerprint']=fingerprint(plan)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.profile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed inputs/source/settings: use a new --out')
        atomic_json(path,plan);result=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run',units=len(units),eligible_sources=len(candidates),out=str(out))));return
        assert_compute_node();validate_gate(a.d1)
        env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native');env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1')
        python=PROJECT/'code/envs/sparsespec/.venv/bin/python'
        for u in units:
            if a.unit and u['name']!=a.unit:continue
            target=out/u['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<30:atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='time budget'));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(python),str(PROJECT/'code/scripts/profile_sparsespec_worker.py'),
                    '--plan',str(path),'--unit',u['name'],'--out',str(target)],env=env,
                    cwd=PROJECT/'code/third_party/SparseSpec',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    atomic_json(out/'PAUSED.json',dict(next_unit=u['name'],reason='unfinished unit timeout; rerun command'));report(out,plan);return
            if code:
                atomic_json(out/'FAILED.json',dict(unit=u['name'],returncode=code));raise RuntimeError(f"Inspect{target/'worker.log'}")
            result=report(out,plan)
        (out/'PAUSED.json').unlink(missing_ok=True);(out/'FAILED.json').unlink(missing_ok=True)
        print(json.dumps(dict(status=result['status'],completed_units=result['completed_units'])))
if __name__=='__main__':main()
