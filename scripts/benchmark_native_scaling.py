"""P2: resumable graph/async fixed-active-batch scaling; CPU-safe planning and reporting."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.native_scaling import paired_summary,requirements
from qspec.native_models import model_output,score_tile_guard
from qspec.runio import manifest_revision
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.sparsespec_check import fingerprint,validate_gate


def make_plan(a):
    revision=manifest_revision(a.model)
    cached=PROJECT/'hf_cache/hub'/('models--'+a.model.replace('/','--'))
    if (cached/'refs/main').read_text().strip()!=revision:raise ValueError('Native AutoConfig/model loader revision differs from manifest')
    shape=json.loads((cached/'snapshots'/revision/'config.json').read_text())
    shape={k:shape[k] for k in ('num_hidden_layers','num_key_value_heads','num_attention_heads','head_dim','vocab_size','max_position_embeddings')}
    batches=sorted(set(map(int,a.batches.split(','))));contexts=sorted(set(map(int,a.contexts.split(','))))
    schedulers=sorted(set(a.schedulers.split(',')))
    if not set(schedulers)<={'greedy','naive'}:raise ValueError('Schedulers must be greedy or naive')
    if min(batches+contexts)<=0 or max(batches)>64:raise ValueError('Positive grid with b<=64 required')
    if not 0<a.mem_fraction<1 or not 16<=a.decode_tokens<=512 or not 1<=a.warmup_tokens<=128:raise ValueError('Invalid measurement sizes/fraction')
    if a.k not in (2,3,4,5,6,7,8,12):raise ValueError('Unsupported native draft length')
    capacity=(512*1024,512*1024) if a.index_capacity=='512k' else (128*1024,256*1024)
    nominal=float(a.model.rsplit('-',1)[-1][:-1])*1e9*2
    cfg=dict(model=a.model,model_revision=revision,shape=shape,nominal_model_bytes=nominal,
             mem_fraction=a.mem_fraction,decode_tokens=a.decode_tokens,warmup_tokens=a.warmup_tokens,
             prefill_query_cap=256,temperature=0.,top_k=20,top_p=.95,budget=.05,min_budget=128,
             index_variant=a.index_capacity,draft_capacity=capacity[0],verify_capacity=capacity[1],
             source_revisions=source_revisions(PROJECT/'code/third_party'),seed=20261123,
             startup_phases='greedy: deterministic round-robin initial_idx before prefill; naive: aligned original bulk startup; native steady transitions unchanged',
             timing='boundary synchronization only; two nonblocking CUDA events per model forward; no serialized component timing',
             warmup='all requests prefilled, then fastest request reaches warmup output slots; EOS/completion disabled',
             stop='fastest request adds N logical committed output slots, all requests stay active')
    units=[dict(name='capacity_kernel_gate',mode='kernel_smoke')]
    sweep=tuple(map(int,a.k_sweep_cell.split(','))) if a.k_sweep_cell else None
    if sweep and (len(sweep)!=2 or sweep[0] not in batches or sweep[1] not in contexts):raise ValueError('k-sweep cell must be in grid')
    for L in contexts:
        for b in batches:
            seed=cfg['seed']+L+b
            req=requirements(b,L,a.decode_tokens,a.warmup_tokens,max(12,a.k))
            if L+req['output_bound']+14>shape['max_position_embeddings']:raise ValueError('Cell exceeds model positional range')
            units.append(dict(name=f'b{b}_L{L}_full',batch=b,context=L,k=a.k,mode='full',scheduler='greedy',seed=seed))
            ks=(4,8,12) if sweep==(b,L) else (a.k,)
            for k in ks:
                for scheduler in schedulers:
                    units.append(dict(name=f'b{b}_L{L}_pillar_k{k}_{scheduler}',batch=b,context=L,k=k,mode='pillar',scheduler=scheduler,seed=seed))
    cfg['kernel_reference_strides']=sorted({u['k']+1 for u in units if u['mode']=='pillar'})
    score_tile_guard(shape,[s-1 for s in cfg['kernel_reference_strides']])
    names=['scripts/benchmark_native_scaling.py','scripts/benchmark_native_scaling_worker.py',
           'qspec/native_scaling.py','qspec/native_models.py','qspec/native_phases.py','qspec/spec.py','qspec/generation.py',
           'qspec/sparsespec_build.py','qspec/sparsespec_check.py','qspec/runio.py',
           'third_party_patches/sparsespec_pillar_capacity_512k.patch']
    names += [str(p.relative_to(PROJECT/'code')) for p in sorted((PROJECT/'code/third_party/SparseSpec/serve').rglob('*.py'))]
    checkout=Path(__file__).resolve().parents[1]
    plan=dict(config=cfg,units=units,source_inventory='producer_checkout_v1',
              source_hashes={name:fingerprint(((PROJECT/'code' if name.startswith('third_party/') else checkout)/name).read_text()) for name in names},
              scope='Synthetic speed diagnostic; native strict correctness FAIL unchanged; actual pool/index/OOM skips retained, no sparse+W4 implementation.')
    plan['fingerprint']=fingerprint(plan);return plan


def report(out,plan):
    results=[]
    for unit in plan['units']:
        path=out/unit['name']/'result.json'
        if path.exists():
            r=json.loads(path.read_text())
            if r['fingerprint']!=plan['fingerprint'] or r['unit']!=unit or r['configuration']!=plan['config']:raise ValueError('Incompatible saved unit')
            results.append(r)
    complete=len(results)==len(plan['units']);pairs=paired_summary(results)
    # Existing exact-grid C2 values only: never interpolate missing cells or call API prefill verification.
    comparator={}
    c2=PROJECT/'results/C/vllm_bf16_v2/timing.jsonl'
    if c2.exists() and plan['config']['model']=='Qwen/Qwen3-1.7B':
        for line in c2.read_text().splitlines():
            r=json.loads(line)
            if r['step']=='target':comparator[r['batch'],r['context_len']]=r['latency_ms']
    for row in pairs:row['vllm_C2_BF16_decode_ms']=comparator.get((row['batch'],row['context']))
    data=dict(status='complete' if complete else 'pending',completed_units=len(results),expected_units=len(plan['units']),
              statuses={r['unit']['name']:r['status'] for r in results},pairs=pairs,scope=plan['scope'])
    atomic_json(out/'scaling_summary.json',data)
    lines=['# P2 native graph/async scaling','',plan['scope'],'',f'Completed units:{len(results)}/{len(plan["units"])}','',
           '| b | L | k | Scheduler | Full ms/loop | Pillar ms/loop | Pillar/full tok/s | E[R] | Existing C2 BF16 ms |',
           '|---|---|---|---|---|---|---|---|---|']
    for r in pairs:
        lines.append(f'| {r["batch"]} | {r["context"]} | {r["k"]} | {r["scheduler"]} | {r["full_ms_per_iteration"]:.3f} | {r["pillar_ms_per_iteration"]:.3f} | {r["observed_ratio"]:.3f} | {r["E_R"]} | {r["vllm_C2_BF16_decode_ms"]} |')
    lines+=['','Full iteration records retain request phases, contexts, graph rows/padding and nested GPU model events.',
            'C2 is prefix-cache paired latency subtraction with different prompts/measurement scope; missing cells stay blank.',
            'DONE means every unit measured or explicitly skipped, not every grid cell fits or correctness PASS.','']
    (out/'scaling_summary.md').write_text('\n'.join(lines));return data


def terminate(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen3-1.7B');p.add_argument('--batches',default='8,16,32,64')
    p.add_argument('--contexts',default='2048,4096,8192,16384');p.add_argument('--k',type=int,help='default8 for1.7B,4 for8B')
    p.add_argument('--schedulers',default='greedy,naive');p.add_argument('--k-sweep-cell',help='b,L in grid, empty disables; default8,8192 for1.7B, disabled for8B')
    p.add_argument('--mem-fraction',type=float,default=.85);p.add_argument('--index-capacity',choices=['stock','512k'],default='512k')
    p.add_argument('--decode-tokens',type=int,default=256);p.add_argument('--warmup-tokens',type=int,default=32)
    p.add_argument('--max-seconds',type=int,default=2700);p.add_argument('--unit');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--out',type=Path);a=p.parse_args()
    a.k=a.k if a.k is not None else (4 if a.model=='Qwen/Qwen3-8B' else 8)
    if a.k_sweep_cell is None:a.k_sweep_cell='' if a.model=='Qwen/Qwen3-8B' else '8,8192'
    a.out=a.out or model_output(PROJECT,'native_scaling',a.model)
    if not 300<=a.max_seconds<=2800:p.error('max-seconds300..2800')
    started=time.monotonic();plan=make_plan(a);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.unit and a.unit not in {u['name'] for u in plan['units']}:p.error('Unknown unit')
    with (out/'.scaling.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed settings/source; use fresh output')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run',units=len(plan['units']),fingerprint=plan['fingerprint'])));return
        assert_compute_node();validate_gate(PROJECT/'results/D/sm80')
        env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0')
        def interrupt(*ignored):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        for unit in plan['units']:
            if a.unit and unit['mode']!='kernel_smoke' and a.unit!=unit['name']:continue
            target=out/unit['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<300:atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='keep five-minute setup window'));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),
                    str(Path(__file__).with_name('benchmark_native_scaling_worker.py')),'--plan',str(path),'--unit',unit['name'],'--out',str(target)],
                    env=env,cwd=PROJECT/'code/third_party/SparseSpec',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):
                    terminate(proc);atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='timeout/turnover'));return
                except BaseException:terminate(proc);raise
            if code:
                text=(target/'worker.log').read_text()
                if unit['mode']!='kernel_smoke' and 'OutOfMemoryError' in text:
                    atomic_json(target/'result.json',dict(status='skipped_runtime_oom',unit=unit,configuration=plan['config'],fingerprint=plan['fingerprint'],reason='Preserved worker.log; do not infer latency for this cell'))
                else:
                    atomic_json(out/'FAILED.json',dict(unit=unit['name'],returncode=code));raise RuntimeError(f'Inspect{target/"worker.log"}')
            state=report(out,plan)
        if state['status']=='complete':(out/'DONE').write_text('All units accounted for; check explicit skips; strict correctness FAIL unchanged.\n')
        (out/'PAUSED.json').unlink(missing_ok=True);(out/'FAILED.json').unlink(missing_ok=True)
        print(json.dumps(state))


if __name__=='__main__':main()
