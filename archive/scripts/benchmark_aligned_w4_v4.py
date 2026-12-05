"""Run matched synthetic SparseSpec timings with validated Marlin weights."""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.native_models import model_output,score_tile_guard
from qspec.runio import manifest_revision
from qspec_archive.scaling_analysis import reconstruct
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.real_overlay import materialize_real_overlay as materialize_overlay
from qspec.w4_manifest_versions import install_versioned_loader
from qspec import w4_draft
install_versioned_loader(w4_draft)
from qspec.w4_runplan import budget_for,matched_units,native_gate
from qspec.full_draft_cache import DRAFT_ATTENTION

SOURCE=Path(__file__).resolve().parents[1]


def grid_units(batch,contexts,k):
    if batch not in (4,8,16,32,64) or not contexts or min(contexts)<256 or len(set(contexts))!=len(contexts):
        raise ValueError('Invalid four-arm grid geometry')
    units=[]
    for context in sorted(contexts):
        for arm in ('bf16_full','bf16_sparse','w4_sparse','w4_full'):
            item=dict(name=f'b{batch}_L{context}_{arm}',batch=batch,context=context,k=k,seed=20261123+context+batch,
                      arm=arm,mode='full' if arm=='bf16_full' else 'pillar',scheduler='naive')
            if arm=='w4_full':item['draft_attention']=DRAFT_ATTENTION
            units.append(item)
    return units


def make_plan(a,out):
    revision=manifest_revision(a.model);cache=PROJECT/'hf_cache/hub'/('models--'+a.model.replace('/','--'))
    if (cache/'refs/main').read_text().strip()!=revision:raise ValueError('Native loader revision differs from manifest')
    config=json.loads((cache/'snapshots'/revision/'config.json').read_text())
    shape={key:config[key] for key in ('num_hidden_layers','num_key_value_heads','num_attention_heads','head_dim','vocab_size','hidden_size','intermediate_size','max_position_embeddings')}
    score_tile_guard(shape,[a.k])
    budget=budget_for(a.manifest.resolve(),shape,a.batch,a.k,int(a.reserve_gib*1024**3))
    proof_config=json.loads((a.manifest.resolve().parent/'plan.json').read_text())['config']
    if proof_config.get('model')!=a.model or proof_config.get('target_model_revision')!=revision:
        raise ValueError('Marlin proof model or revision differs')
    if a.model=='Qwen/Qwen3-8B' and proof_config.get('proof_version')!=4:
        raise ValueError('8B integration requires a version4 proof')
    gate=native_gate(a.native_gate,shape,a.k,PROJECT)
    if not 0<a.mem_fraction<1 or not 16<=a.decode_tokens<=512 or not 1<=a.warmup_tokens<=128:raise ValueError('Invalid window/fraction')
    contexts=list(map(int,a.contexts.split(',')))
    units=grid_units(a.batch,contexts,a.k) if a.four_arms else matched_units(a.batch,contexts,a.k)
    if max(contexts)+a.decode_tokens+a.warmup_tokens+2*(a.k+1)+32>shape['max_position_embeddings']:raise ValueError('Context exceeds model limit')
    overlay,info=materialize_overlay(PROJECT,out)
    manifest_root=a.manifest.resolve().parent
    proof_paths=[a.manifest.resolve(),manifest_root/'plan.json',manifest_root/'summary.json',*[p.parent/'result.json' for p in budget.manifest.layer_paths]]
    cfg=dict(model=a.model,model_revision=revision,shape=shape,batch=a.batch,k=a.k,mem_fraction=a.mem_fraction,
             nominal_model_bytes=budget.reserved_model_bytes,kv_policy='Identical conservative target+packed+reserve charge for all arms',
             reserve_bytes=budget.reserve_bytes,decode_tokens=a.decode_tokens,warmup_tokens=a.warmup_tokens,
             prefill_query_cap=256,top_k=20,top_p=.95,temperature=0.,budget=.05,min_budget=128,
             draft_capacity=512*1024,verify_capacity=512*1024,source_revisions=source_revisions(PROJECT/'code/third_party'),
             draft_manifest=str(a.manifest.resolve()),marlin_plan_fingerprint=budget.manifest.plan_fingerprint,
             marlin_proof_files={str(p):digest(p) for p in proof_paths},native_gate=gate,
             overlay_path=str(overlay),overlay_files=info['overlay_files'],overlay_identity=info['identity'],
             manifest_loader='strict_legacy_or_v4_v1',seed=20261123,sampler='Project greedy warped target; no activation/KV quantization',
             strict_correctness='Native strict FAIL unchanged; local role/cache smoke does not certify full target law')
    names=['scripts/benchmark_aligned_w4_v4.py','scripts/aligned_w4_worker_v4.py','qspec/w4_manifest_versions.py','qspec/marlin_reference_v4.py','qspec/real_overlay.py','scripts/benchmark_native_scaling_worker.py',
           'qspec/w4_draft.py','qspec/w4_overlay.py','qspec/w4_preflight.py','qspec/w4_runplan.py',
           'qspec/native_scaling.py','qspec/native_models.py','qspec/native_phases.py','qspec/scaling_analysis.py',
           'qspec/generation.py','qspec/sparsespec_build.py','qspec/sparsespec_check.py','qspec/spec.py',
           'third_party_patches/sparsespec_aligned_w4_impl.patch']
    names += [str(p.relative_to(PROJECT/'code')) for p in sorted((PROJECT/'code/third_party/SparseSpec/serve').rglob('*.py'))]
    names.append('qspec/full_draft_cache.py')
    plan=dict(config=cfg,units=units,source_hashes={name:fingerprint(((PROJECT/'code' if name.startswith('third_party/') else SOURCE)/name).read_text()) for name in names},
              scope='Aligned TP1 synthetic timing after full Marlin/native-kernel/local integration gates; no model exactness or end-to-end speed claim before audit.')
    plan['fingerprint']=fingerprint(plan);return plan


def report(out,plan):
    results={};audits={}
    for unit in plan['units']:
        path=out/unit['name']/'result.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        if r['unit']!=unit or r['configuration']!=plan['config'] or r['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed integration result')
        if r['status']=='measured':
            if r.get('integration_gate',{}).get('status')!='PASS' or r.get('target_weights_unchanged') is not True:
                raise ValueError('Measured integration unit lacks local gate/target isolation proof')
            audits[unit['name']]=reconstruct(r)
            rounds=r.get('raw_rounds',[])
            if len(rounds)!=r['rounds']:raise ValueError('Incomplete verifier ledger')
            if unit['mode']=='pillar':
                proposed=sum(e['proposed'] for e in rounds);appended=sum(len(e['appended']) for e in rounds)
                if not rounds or appended!=r['logical_output_tokens'] or not math.isclose(appended/len(rounds),r['E_R']):raise ValueError('Verifier ledger and window differ')
                if not math.isclose(proposed/len(rounds),r['mean_proposals']):raise ValueError('Proposal ledger differs')
                for e in rounds:
                    if e['after_output']-e['before_output']!=len(e['appended']) or e['kv_after']!=e['kv_before']-(e['proposed']+1-len(e['appended'])):
                        raise ValueError('Verifier rollback ledger differs')
        elif r['status'] not in ('skipped_pool_capacity','skipped_index_capacity'):raise ValueError('Invalid unit status')
        results[unit['name']]=r
    table=[]
    for L in sorted({u['context'] for u in plan['units']}):
        group={r['unit']['arm']:r for r in results.values() if r['unit']['context']==L and r['status']=='measured'}
        if len({r['target_weight_content_fingerprint'] for r in group.values()})>1:raise ValueError('Target bytes differ across paired arms')
        for arm,r in group.items():
            full=group.get('bf16_full');control=group.get('bf16_sparse')
            table.append(dict(batch=r['unit']['batch'],context=L,arm=arm,output_tokens_per_second=r['output_tokens_per_second'],
                milliseconds_per_loop=r['milliseconds_per_engine_iteration'],E_R=r['E_R'],
                versus_full=r['output_tokens_per_second']/full['output_tokens_per_second'] if full else None,
                versus_bf16_sparse=r['output_tokens_per_second']/control['output_tokens_per_second'] if control else None,
                k_plus_2=r['unit']['k']+2,role_banks=r['role_graph_banks'],context_range=r['context_range']))
    summary=dict(status='complete' if len(results)==len(plan['units']) else 'pending',completed=list(results),expected=len(plan['units']),
                 table=table,raw_accounting_audits=audits,scope=plan['scope'],strict_correctness=plan['config']['strict_correctness'])
    atomic_json(out/'aligned_summary.json',summary)
    lines=['# Aligned W4 diagnostic','',plan['scope'],'',f'Coverage:{len(results)}/{len(plan["units"])}.','',
           '| b | L | Arm | Output slots/s | ms/loop incl STALL | vs BF16 full | vs BF16 sparse | E[R] |','|---|---|---|---|---|---|---|---|']
    for row in table:lines.append(f'| {row["batch"]} | {row["context"]} | {row["arm"]} | {row["output_tokens_per_second"]:.3f} | {row["milliseconds_per_loop"]:.3f} | {row["versus_full"]} | {row["versus_bf16_sparse"]} | {row["E_R"]} |')
    lines += ['', 'Graph banks and conservative KV reserve match across arms. Local gates are not a full native correctness certificate.',
              'All loops include STALL; raw verifier IDs/rollback and exact window endpoints are saved. Synthetic greedy workload only.','']
    (out/'aligned_summary.md').write_text('\n'.join(lines));return summary


def terminate(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--native-gate',type=Path)
    p.add_argument('--model',choices=('Qwen/Qwen3-1.7B','Qwen/Qwen3-8B'),default='Qwen/Qwen3-8B');p.add_argument('--batch',type=int,default=8)
    p.add_argument('--four-arms',action='store_true',help='Measure the regular grid including W4 full-context draft attention')
    p.add_argument('--contexts',default='2048,4096');p.add_argument('--k',type=int,help='default8 for1.7B,4 for8B')
    p.add_argument('--mem-fraction',type=float,default=.85);p.add_argument('--reserve-gib',type=float)
    p.add_argument('--decode-tokens',type=int,default=256);p.add_argument('--warmup-tokens',type=int,default=32)
    p.add_argument('--max-seconds',type=int,default=2700);p.add_argument('--out',type=Path)
    p.add_argument('--unit');p.add_argument('--dry-run',action='store_true');p.add_argument('--describe',action='store_true');a=p.parse_args()
    a.k=a.k if a.k is not None else (4 if a.model=='Qwen/Qwen3-8B' else 8)
    small=a.model=='Qwen/Qwen3-1.7B'
    if a.out is None and (a.four_arms or small):p.error('Specify --out for a new grid')
    a.out=a.out or PROJECT/'results/P2/aligned_w4_8b_v4'
    a.manifest=a.manifest or PROJECT/'results/P2'/('marlin_gate' if small else 'marlin_gate_8b_fp32_v4')/'marlin_manifest.json'
    a.native_gate=a.native_gate or PROJECT/'results/P2'/('native_scaling_small' if small else 'native_scaling_small_8b_m70_p28')/'capacity_kernel_gate/result.json'
    a.reserve_gib=a.reserve_gib if a.reserve_gib is not None else (5. if a.model=='Qwen/Qwen3-8B' else 4.)
    if a.describe:
        print(json.dumps(dict(model=a.model,k=a.k,out=str(a.out),reserve_gib=a.reserve_gib,arms=['bf16_full','bf16_sparse','w4_sparse']+(['w4_full'] if a.four_arms else []),batch=a.batch,contexts=a.contexts,
            required_full_marlin_gate=str(a.manifest),required_native_kernel_gate=str(a.native_gate),
            state='description only; no GPU gate bypass, source/model loading or benchmark')));return
    if not 300<=a.max_seconds<=2800:p.error('max-seconds300..2800')
    for required in (a.manifest,a.native_gate):
        if not required.exists():p.error(f'Required GPU proof not available:{required}. No integration unit launched.')
    started=time.monotonic();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.aligned.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a,out);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed integration settings/sources; use fresh output')
        if a.unit and a.unit not in {u['name'] for u in plan['units']}:p.error('Unknown unit')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(state='dry_run_gates_valid',units=len(plan['units']),fingerprint=plan['fingerprint'])));return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env['PYTHONPATH']=os.pathsep.join([plan['config']['overlay_path'],str(SOURCE),env['PYTHONPATH']])
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0');env.pop('VLLM_MARLIN_INPUT_DTYPE',None)
        def interrupt(*ignored):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        for unit in plan['units']:
            if a.unit and a.unit!=unit['name']:continue
            target=out/unit['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<300:atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='keep five-minute setup window'));return
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(SOURCE/'scripts/aligned_w4_worker_v4.py'),
                    '--plan',str(path),'--unit',unit['name'],'--out',str(target)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):
                    terminate(proc);atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='timeout/turnover'));return
                except BaseException:terminate(proc);raise
            if code:
                atomic_json(out/'FAILED.json',dict(unit=unit['name'],returncode=code,log=str(target/'worker.log')))
                raise RuntimeError('Integration gate/worker failed; preserve artifacts, no automatic bypass')
            state=report(out,plan)
        if state['status']=='complete':(out/'DONE').write_text('Requested diagnostic units accounted for; native exactness unresolved.\n')
        (out/'PAUSED.json').unlink(missing_ok=True);(out/'FAILED.json').unlink(missing_ok=True)
        print(json.dumps(dict(status=state['status'],completed=len(state['completed']))))


if __name__=='__main__':main()
