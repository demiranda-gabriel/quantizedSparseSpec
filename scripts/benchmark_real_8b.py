"""Version-aware Qwen3 real AIME/MATH timing and instrumented diagnosis; resume by arm."""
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
from qspec.native_models import score_tile_guard
from qspec.real_workload import SAMPLING,fp
from qspec.runio import manifest_revision
from qspec.sparsespec_build import assert_compute_node,build_environment,source_revisions
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.real_overlay import materialize_real_overlay
from qspec.w4_runplan import budget_for,native_gate
from qspec.w4_manifest_versions import install_versioned_loader
from qspec import w4_draft
from qspec.full_draft_cache import DRAFT_ATTENTION,POLICY as FULL_DRAFT_POLICY
install_versioned_loader(w4_draft)
# Executing checkout; equals PROJECT/'code' on master, a sibling git worktree otherwise.
SOURCE = Path(__file__).resolve().parents[1]

ARMS=('bf16_full','bf16_sparse','w4_sparse','w4_full')
DEFAULT_ARMS=('bf16_full','bf16_sparse','w4_sparse')
SPARSE_ARMS=('bf16_sparse','w4_sparse')
REFILL_PER_EVENT='prefill_query_cap_shared_by_admitted_requests_per_event'
NATIVE_MAX_SELECTED=6*1024  # unchanged native PillarCachePtr.MAX_LEN_SELECTED_KV_CACHE; token_budget must stay below it


def parse_arms(text):
    arms=[x.strip() for x in text.split(',') if x.strip()]
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(ARMS):raise ValueError(f'--arms must be distinct names from {ARMS}')
    return tuple(a for a in ARMS if a in arms)


def check_budget(ratio,minimum,arms,max_context):
    if not (0<ratio<=1) or type(minimum) is not int or not 1<=minimum<NATIVE_MAX_SELECTED:raise ValueError('Sparse budget ratio (0,1] and min budget 1..6143 required')
    if set(arms)&set(SPARSE_ARMS) and max(minimum,math.ceil(max_context*ratio))>=NATIVE_MAX_SELECTED:
        raise ValueError('Sparse token budget would reach native selected-buffer capacity at the longest context')


def make_plan(a,out):
    workload=json.loads(a.workload.read_text())
    if fp({k:v for k,v in workload.items() if k!='fingerprint'})!=workload['fingerprint']:raise ValueError('Corrupt real workload')
    # P6: a workload may declare its own temperature (0.3, 0.6 or 1.0); every other sampling field stays the project value.
    if workload['sampling']!=dict(SAMPLING,temperature=workload['sampling'].get('temperature')) or workload['sampling']['temperature'] not in (.3,.6,1.):
        raise ValueError('Real workload differs from project sampling')
    graded=workload.get('graded',True)
    if type(graded) is not bool or (graded and any('gold_answer' not in e for e in workload['entries'])):raise ValueError('Graded workload requires gold answers')
    model=workload['model'];revision=manifest_revision(model)
    if getattr(a,'model',model)!=model:raise ValueError('Selected model and workload differ')
    cache=PROJECT/'hf_cache/hub'/('models--'+model.replace('/','--'))
    if workload['model_revision']!=revision or (cache/'refs/main').read_text().strip()!=revision:raise ValueError('Real model revision differs')
    config=json.loads((cache/'snapshots'/revision/'config.json').read_text())
    shape={key:config[key] for key in ('num_hidden_layers','num_key_value_heads','num_attention_heads','head_dim','vocab_size','hidden_size','intermediate_size','max_position_embeddings')}
    score_tile_guard(shape,[a.k]);gate=native_gate(a.native_gate,shape,a.k,PROJECT)
    arms=parse_arms(a.arms)
    alternate_budget=getattr(a,'alternate_budget',False)
    if alternate_budget and (not set(arms)<=set(SPARSE_ARMS) or a.budget_ratio!=.20):
        raise ValueError('Forced 5%/20% alternation requires sparse arms and --budget-ratio .20')
    batches=sorted(set(map(int,a.batches.split(','))))
    if not batches or any(b not in (4,8,16,24,32) or b>len(workload['entries']) for b in batches):raise ValueError('Real batches4/8/16/24/32 require enough scored observations')
    if not 0<a.mem_fraction<1 or not 300<=a.arm_seconds<=2300:raise ValueError('Invalid memory fraction or arm budget')
    if a.diagnostic_cap is not None and not 16<=a.diagnostic_cap<16384:raise ValueError('Diagnostic cap16..16383')
    if max(len(e['prompt_token_ids']) for e in workload['entries'])+16384+a.k+2>shape['max_position_embeddings']:raise ValueError('Real context exceeds model limit')
    cap=a.diagnostic_cap if a.diagnostic_cap is not None else workload['sampling']['max_new_tokens']
    check_budget(a.budget_ratio,a.min_budget,arms,max(len(e['prompt_token_ids']) for e in workload['entries'])+cap+a.k+2)
    overlay,info=materialize_real_overlay(PROJECT,out);units=[];proof_paths=set()
    for b in batches:
        reserve=a.reserve_gib if a.reserve_gib is not None else {4:5.,8:4.,16:5.,24:5.,32:6.}[b]
        budget=budget_for(a.manifest.resolve(),shape,b,a.k,int(reserve*1024**3))
        proof_paths.update([a.manifest.resolve(),a.manifest.resolve().parent/'plan.json',a.manifest.resolve().parent/'summary.json',
                            *[p.parent/'result.json' for p in budget.manifest.layer_paths]])
        for arm in arms:
            units.append(dict(name=f'b{b}_{arm}',batch=b,k=a.k,arm=arm,mode='full' if arm=='bf16_full' else 'pillar',
                nominal_model_bytes=budget.reserved_model_bytes,reserve_bytes=budget.reserve_bytes))
            if arm=='w4_full':units[-1]['draft_attention']=DRAFT_ATTENTION
    cfg=dict(manifest_loader='strict_legacy_or_v4_v1',timing_only=a.timing_only,profile_components=a.profile_components,model=model,model_revision=revision,shape=shape,k=a.k,mem_fraction=a.mem_fraction,
        workload_path=str(a.workload.resolve()),workload_sha256=digest(a.workload),workload_fingerprint=workload['fingerprint'],
        sampling=workload['sampling'],diagnostic_cap=a.diagnostic_cap,arm_seconds=a.arm_seconds,cuda_launch_blocking=a.launch_blocking,
        source_revisions=source_revisions(PROJECT/'code/third_party'),native_gate=gate,draft_manifest=str(a.manifest.resolve()),
        marlin_plan_fingerprint=budget.manifest.plan_fingerprint,marlin_proof_files={str(p):digest(p) for p in sorted(proof_paths)},
        overlay_path=str(overlay),overlay_files=info['overlay_files'],overlay_identity=info['identity'],
        prefill_query_cap=256,draft_capacity=512*1024,verify_capacity=512*1024,budget=a.budget_ratio,min_budget=a.min_budget,
        correctness='Actual-q sentinel and per-emitted-token target support recorded; independent dense teacher-forced gate required before target-law claim')
    # Default arms keep the original config keys; additions are recorded only when used.
    if arms!=DEFAULT_ARMS:cfg['arms']=list(arms)
    if not graded:cfg['graded']=False
    if alternate_budget:cfg['budget_policy']='alternate_5_20_by_request_round'
    # Opt-in fair request loading; absent key = original 256//batch chunk for every refill (old runs reproducible).
    if getattr(a,'refill_chunk_per_event',False):cfg['refill_policy']=REFILL_PER_EVENT
    if 'w4_full' in arms:cfg['w4_full_draft']=FULL_DRAFT_POLICY
    names=['scripts/benchmark_real_8b.py','qspec/full_draft_cache.py','scripts/real_8b_worker.py','qspec/real_workload_8b.py','qspec/w4_manifest_versions.py','qspec/marlin_reference_v4.py','scripts/benchmark_aligned_real_modes.py','scripts/aligned_real_modes_worker.py','qspec/real_modes.py',
        'qspec/real_modes_sampling.py','qspec/fast_warp.py','qspec/real_modes_selection.py','qspec/real_profile.py','scripts/benchmark_aligned_real.py','scripts/aligned_real_worker.py','qspec/real_native.py','qspec/real_native_sampling.py',
        'qspec/real_trace.py','qspec/real_sampling.py','qspec/real_workload.py','qspec/real_overlay.py','qspec/real_selection.py','qspec/spec.py','qspec/grade.py',
        'qspec/w4_draft.py','qspec/w4_overlay.py','qspec/w4_preflight.py','qspec/w4_runplan.py','qspec/native_models.py',
        'qspec/sparsespec_build.py','qspec/sparsespec_check.py','qspec/generation.py','qspec/runio.py',
        'third_party_patches/sparsespec_aligned_w4_impl.patch']
    names.extend(['qspec/overhead_rows.py','qspec/overhead_cdf.py'])
    overhead={key:getattr(a,key,False) for key in ('stage_rows','parallel_cdf','fold_stall')}
    plan=dict(config=cfg,units=units,overhead=overhead,source_hashes={n:fingerprint((SOURCE/n).read_text()) for n in names},
        scope='Real-prompt end-to-end inference including all prefill/refill/sampling/support tracing; fixed scored cohort; EOS/cap inclusive; correctness pending independent target-law audit')
    cfg['measurement_mode']='timing_only' if a.timing_only else 'instrumented'
    cfg['correctness']=('Seeded replay parity required against instrumented engine before timing use; tracing and q sentinel DISABLED. '
        if a.timing_only else 'Instrumented actual-q and full target supports; independent preservation gate required. ')+        'Existing HF teacher gate FAIL remains unresolved; no HF-equivalence or target-law certification from timing/parity.'
    plan['scope']='Separate-v2 real inference; unchanged full-vocab sampler/RNG and k+2 phase schedule. '+        ('Support recording, q sentinels, full probability scans and full KV-prefix scans disabled; cheap bounds/ownership and live-row compaction retained.' if a.timing_only else 'Full original instrumentation retained.')
    if a.profile_components:plan['scope']+=' COMPONENT PROFILE: diagnostic overhead, unsuitable for poster throughput.'
    plan['fingerprint']=fingerprint(plan);return plan


def report(out,plan):
    rows=[];complete=[];paired={}
    for unit in plan['units']:
        path=out/unit['name']/'result.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        if r['unit']!=unit or r['configuration']!=plan['config'] or r['fingerprint']!=plan['fingerprint']:raise ValueError('Mixed real-arm result')
        if r['status'] not in ('measured','infeasible_pool'):raise ValueError('Incomplete real arm cannot count as completed')
        if r['status']=='measured':
            if r['integration_gate']['status']!='PASS' or not r['target_weights_unchanged']:raise ValueError('Missing integration/target-byte evidence')
            if plan['config']['timing_only']:
                if r['trace_rows']!=0 or r['q_sentinel']['status']!='disabled':raise ValueError('Mixed timing-only evidence')
            else:
                if r['trace_rows']!=r['output_tokens']:raise ValueError('Missing instrumented supports')
                if unit['mode']=='pillar' and r['q_sentinel']['checked_request_rounds']!=r['round_count']:raise ValueError('Missing actual-q rounds')
            identity=(r['target_weight_content_fingerprint'],r['kv_capacity'],r['gpu_total_bytes'],json.dumps(r['charged_resources'],sort_keys=True))
            if unit['batch'] in paired and paired[unit['batch']]!=identity:raise ValueError('Paired real arms differ in target bytes or matched KV resources')
            paired[unit['batch']]=identity
        complete.append(unit['name'])
        rows.append(dict(batch=unit['batch'],arm=unit['arm'],status=r['status'],
            **{key:r.get(key) for key in ('output_tokens_per_second','scored_output_tokens_per_second','E_R','accuracy','context','filler_tokens')}))
    for row in rows:
        group={r['arm']:r for r in rows if r['batch']==row['batch'] and r['status']=='measured'}
        row['versus_full']=row['output_tokens_per_second']/group['bf16_full']['output_tokens_per_second'] if row['status']=='measured' and 'bf16_full' in group else None
        row['versus_bf16_sparse']=row['output_tokens_per_second']/group['bf16_sparse']['output_tokens_per_second'] if row['status']=='measured' and 'bf16_sparse' in group else None
    summary=dict(status='complete' if len(complete)==len(plan['units']) else 'pending',completed=complete,expected=len(plan['units']),
        table=rows,scope=plan['scope'],diagnostic=plan['config']['diagnostic_cap'] is not None,correctness=plan['config']['correctness'])
    atomic_json(out/'real_summary.json',summary)
    lines=['# Real-prompt aligned inference','',plan['scope'],'',
        '| B | Arm | Status | Output tok/s | Scored tok/s | E[R] | Accuracy | vs full |',
        '|---|---|---|---|---|---|---|---|']
    for r in rows:lines.append(f'| {r["batch"]} | {r["arm"]} | {r["status"]} | {r["output_tokens_per_second"]} | {r["scored_output_tokens_per_second"]} | {r["E_R"]} | {r["accuracy"]} | {r["versus_full"]} |')
    lines+=['',plan['config']['correctness'],'Diagnostic output cap: '+str(plan['config']['diagnostic_cap']),'']
    (out/'real_summary.md').write_text('\n'.join(lines));return summary


def stop(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('Qwen/Qwen3-1.7B','Qwen/Qwen3-8B'),default='Qwen/Qwen3-8B')
    p.add_argument('--workload',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--native-gate',type=Path)
    p.add_argument('--batches',default='8,16');p.add_argument('--k',type=int)
    p.add_argument('--arms',default=','.join(DEFAULT_ARMS),help='Comma list from '+','.join(ARMS)+'; w4_full = W4 draft weights with full-context draft attention')
    p.add_argument('--budget-ratio',type=float,default=.05,help='Sparse-arm attention budget fraction (native budget_ratio); recorded as config.budget')
    p.add_argument('--alternate-budget',action='store_true',help='Alternate 5%% and 20%% per request after each verified round, staggered by slot')
    p.add_argument('--min-budget',type=int,default=128,help='Sparse-arm minimum token budget (native num_min_budget); recorded as config.min_budget')
    p.add_argument('--mem-fraction',type=float,default=.85);p.add_argument('--reserve-gib',type=float,default=5.)
    p.add_argument('--arm-seconds',type=int,default=1800);p.add_argument('--max-seconds',type=int,default=2700)
    p.add_argument('--diagnostic-cap',type=int);p.add_argument('--unit');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--stage-rows',action='store_true')
    p.add_argument('--parallel-cdf',action='store_true')
    p.add_argument('--fold-stall',action='store_true')
    p.add_argument('--refill-chunk-per-event',action='store_true',help='Fair request loading: each refill event prefills (batch*chunk)//admitted tokens per admitted request per step, identically for every arm; default keeps 256//batch')
    p.add_argument('--launch-blocking',action='store_true',help='Diagnostic CUDA_LAUNCH_BLOCKING=1; saved in plan, unsuitable for throughput claims')
    p.add_argument('--timing-only',action='store_true',help='Disable expensive validation only; require seeded instrumented replay parity before timing use')
    p.add_argument('--profile-components',action='store_true',help='Diagnostic inclusive CPU/CUDA spans; unsuitable for poster throughput')
    p.add_argument('--out',type=Path);a=p.parse_args()
    small=a.model=='Qwen/Qwen3-1.7B'
    proofs=PROJECT/'results/P2'
    a.workload=a.workload or proofs/('real_workload_1p7b' if small else 'real_workload_8b')/'workload.json'
    if not small and a.manifest is None and a.batches.strip()=='4':
        a.manifest=PROJECT/'results/P4_astra/marlin_8b_b4/marlin_manifest.json'
    a.manifest=a.manifest or proofs/('marlin_gate' if small else 'marlin_gate_8b_fp32_v4')/'marlin_manifest.json'
    a.native_gate=a.native_gate or proofs/('native_scaling_small' if small else 'native_scaling_small_8b_m70_p28')/'capacity_kernel_gate/result.json'
    if a.k is None:a.k=8 if small else 4
    a.out=a.out or proofs/('real_1p7b_optimized' if small else 'real_8b_v4')
    if not 300<=a.max_seconds<=2800:p.error('max-seconds300..2800')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with (out/'.real.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=make_plan(a,out);path=out/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Changed real-run plan/sources; use a fresh output')
        if a.unit and a.unit not in {u['name'] for u in plan['units']}:p.error('Unknown real unit')
        atomic_json(path,plan);state=report(out,plan)
        if a.dry_run:print(json.dumps(dict(status='dry_run_gates_valid',fingerprint=plan['fingerprint'],units=len(plan['units']))));return
        assert_compute_node();env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env.update(PYTHONPATH=os.pathsep.join([plan['config']['overlay_path'],str(SOURCE),env['PYTHONPATH']]),
                   LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0')
        env.pop('VLLM_MARLIN_INPUT_DTYPE',None)
        env['CUDA_LAUNCH_BLOCKING']='1' if a.launch_blocking else '0'
        def interrupted(*ignored):raise KeyboardInterrupt()
        signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
        for unit in plan['units']:
            if a.unit and a.unit!=unit['name']:continue
            target=out/unit['name'];target.mkdir(exist_ok=True)
            if (target/'result.json').exists():continue
            remaining=a.max_seconds-(time.monotonic()-started)-15
            if remaining<a.arm_seconds+300:
                atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='Whole-arm setup/run budget does not fit remaining allocation'));break
            with (target/'worker.log').open('a') as log:
                proc=subprocess.Popen([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'),str(SOURCE/'scripts/real_8b_worker.py'),
                    '--plan',str(path),'--unit',unit['name'],'--out',str(target)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=remaining)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):stop(proc);atomic_json(out/'PAUSED.json',dict(next_unit=unit['name'],reason='Allocation turnover; restart incomplete arm'));return
                except BaseException:stop(proc);raise
            if code:
                atomic_json(out/'FAILED.json',dict(unit=unit['name'],returncode=code,log=str(target/'worker.log')))
                raise RuntimeError('Real arm failed; partial observations are diagnostic only')
            state=report(out,plan)
        if state['status']=='complete':(out/'DONE').write_text('All real arms accounted for. Independent target-law gate still required.\n')
        print(json.dumps(dict(status=state['status'],completed=len(state['completed']))))


if __name__=='__main__':main()
