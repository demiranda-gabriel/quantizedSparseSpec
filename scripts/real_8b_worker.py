"""GPU-only version-aware 8B native real-prompt timing/profile arm; no synthetic workload hooks."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_build import assert_compute_node,assert_cuda_major,source_revisions
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.w4_runplan import native_gate


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--unit',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert_compute_node()
    plan=json.loads(a.plan.read_text());cfg=plan['config'];unit=next(u for u in plan['units'] if u['name']==a.unit)
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt real-run plan')
    for name,sha in plan['source_hashes'].items():
        if fingerprint((Path(__file__).resolve().parents[1]/name).read_text())!=sha:raise ValueError('Changed real-run source:'+name)
    for name,sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path'])/name)!=sha:raise ValueError('Changed real source overlay')
    for path,sha in cfg['marlin_proof_files'].items():
        if digest(path)!=sha:raise ValueError('Changed Marlin proof')
    if native_gate(cfg['native_gate']['path'],cfg['shape'],unit['k'],PROJECT)!=cfg['native_gate']:raise ValueError('Changed native proof')
    if source_revisions(PROJECT/'code/third_party')!=cfg['source_revisions']:raise ValueError('Changed native revisions')
    if digest(cfg['workload_path'])!=cfg['workload_sha256']:raise ValueError('Changed real workload')
    workload=json.loads(Path(cfg['workload_path']).read_text())
    if cfg['diagnostic_cap'] is not None:workload=dict(workload,sampling=dict(workload['sampling'],max_new_tokens=cfg['diagnostic_cap']))
    import torch
    import flashinfer
    assert_cuda_major(torch.version.cuda,Path(os.environ['CUDA_HOME']))
    if not __debug__ or torch.cuda.get_device_capability()!=(8,0):raise RuntimeError('Real native arm requires assertions and SM80')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise RuntimeError('Wrong FlashInfer build')
    import serve.run as native
    from qspec.w4_manifest_versions import install_versioned_loader
    import serve.model.w4_draft as artifact_module
    install_versioned_loader(artifact_module)
    from serve.model.w4_draft import MarlinBackend,PackedDraftLinear,assert_target_unchanged,load_manifest
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from qspec.real_modes import ModeEngine,REFILL_PER_EVENT
    if cfg.get('refill_policy',REFILL_PER_EVENT)!=REFILL_PER_EVENT:raise ValueError('Unknown refill policy')
    from qspec.real_trace import save_trace,summarize_real
    from qspec.real_workload import grade_completion
    from qspec.w4_preflight import integration_preflight
    from qspec.real_workload_8b import capacity_requirement
    from qspec.real_modes_sampling import W4_DRAFT_ARMS
    full_draft=unit['arm']=='w4_full'
    if full_draft!=(unit.get('draft_attention')=='full_kv_indices') or (full_draft and unit['mode']!='pillar'):raise ValueError('w4_full unit/draft-attention identity differs')
    draft_attention=None
    if full_draft:
        # Process-local: this worker runs only this arm; installed before any cache/graph exists.
        from serve.request.request import Request
        from qspec.full_draft_cache import install_full_draft_attention
        draft_attention,_=install_full_draft_attention(PillarCachePtr,Request)
    if Path(native.__file__).resolve()!=Path(cfg['overlay_path'])/'serve/run.py':raise RuntimeError('Wrong native overlay')
    manifest=load_manifest(cfg['draft_manifest'],cfg['shape'],(unit['batch'],))
    if manifest.plan_fingerprint!=cfg['marlin_plan_fingerprint']:raise ValueError('Changed Marlin manifest')
    MarlinBackend(manifest)
    PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN=cfg['draft_capacity'];PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN=cfg['verify_capacity']
    state={}
    def run(model,kv_pool,reqs,**kwargs):
        state['model']=model
        if model.budget.reserved_model_bytes!=unit['nominal_model_bytes']:raise RuntimeError('Real matched pool charge differs')
        capacity=capacity_requirement(cfg['shape'],unit['batch'],unit['k'],
            max(len(e['prompt_token_ids']) for e in workload['entries']),workload['sampling']['max_new_tokens'])
        capacity.update(actual_pages=int(kv_pool.capacity),sufficient=capacity['worst_case_pages']<kv_pool.capacity)
        state['capacity']=capacity
        if not capacity['sufficient']:raise MemoryError('Full cohort cap cannot fit matched physical KV pool:'+str(capacity))
        target_count=sum(isinstance(m,PackedDraftLinear) for m in model.target.model.modules())
        draft_count=sum(isinstance(m,PackedDraftLinear) for m in model.draft.model.modules())
        if target_count or draft_count!=(4*cfg['shape']['num_hidden_layers'] if unit['arm'] in W4_DRAFT_ARMS else 0):raise RuntimeError('Actual packed module role count failed')
        if unit['mode']=='pillar' and kv_pool.kv_cache_class is not PillarCachePtr:raise RuntimeError('Unexpected native cache class')
        if (getattr(kv_pool.kv_cache_class,'FULL_DRAFT_ATTENTION',None) is not None)!=full_draft:raise RuntimeError('Draft attention installation differs from arm')
        state['packed_module_counts']=dict(target=target_count,draft=draft_count)
        state['gate']=integration_preflight(model,kv_pool,batch=unit['batch'],k=unit['k'],vocab=cfg['shape']['vocab_size'],seed=20261124,cache_mode='pillar_full_draft' if full_draft else unit['mode'])
        engine=ModeEngine(model,kv_pool,workload,unit['arm'],unit['batch'],unit['k'],kwargs,cfg['arm_seconds'],
            selection_sink=None if cfg['timing_only'] else lambda event:atomic_json(a.out/'selection_progress.json',event),
            timing_only=cfg['timing_only'],profile_components=cfg['profile_components'],
            alternate_budget=bool(cfg.get('budget_policy')),refill_chunk_per_event=cfg.get('refill_policy')==REFILL_PER_EVENT,**plan['overhead']);state['engine']=engine
        engine.run();return engine.completed
    native.run_base_scheduler=run;native.run_spec_scheduler=run
    def timeout(*ignored):raise TimeoutError('Allocation interruption; partial arm cannot publish primary metrics')
    signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGINT,timeout)
    a.out.mkdir(parents=True,exist_ok=True)
    primary_error=None
    try:
        mode=dict(bf16_full='bf16_full',bf16_sparse='bf16_control',w4_sparse='w4',w4_full='w4')[unit['arm']]
        native.run_inference([],model_name=cfg['model'],max_batch_size=unit['batch'],tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=True,kv_cache=unit['mode'],admit_policy='oracle',batch_policy='naive',
            chunk_size=cfg['prefill_query_cap']//unit['batch'],clip_length=max(len(e['prompt_token_ids']) for e in workload['entries'])+16384+2*(unit['k']+1),
            dtype='bfloat16',spec_stride=unit['k'],budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],temperature=workload['sampling']['temperature'],result_dir=None,
            draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode=mode,draft_reserve_bytes=unit['reserve_bytes'])
    except (TimeoutError,MemoryError) as exc:
        primary_error=exc
        engine=state.get('engine')
        partial=dict(status='infeasible_pool' if isinstance(exc,MemoryError) else 'partial_timeout',reason=str(exc),unit=unit,
            configuration=cfg,fingerprint=plan['fingerprint'],completed_scored=sum(r.real_entry['scored'] for r in engine.completed) if engine else 0,
            rule='No throughput or accuracy for incomplete scored cohort. Completed whole arms remain reusable.')
        atomic_json(a.out/'partial.json',partial)
        if isinstance(exc,MemoryError):atomic_json(a.out/'result.json',partial);return
        raise
    except BaseException as exc:
        primary_error=exc;engine=state.get('engine')
        atomic_json(a.out/'failure_diagnostics.json',dict(error_type=type(exc).__name__,error=str(exc),
            selection_checks=engine.selection_checks if engine else 0,last_selection_events=engine.selection_trace if engine else [],
            completed_requests=len(engine.completed) if engine else 0,request_rounds=len(engine.rounds) if engine else 0,
            last_iterations=engine.iterations[-16:] if engine else []))
        raise
    finally:
        if state.get('model') is not None:
            try:assert_target_unchanged(state['model'].target.model,state['model'].target_weight_snapshot,True)
            except BaseException as audit_error:
                if primary_error is None:raise
                atomic_json(a.out/'target_audit_after_failure.json',dict(status='not_certified',error=str(audit_error),primary_error=str(primary_error)))
    engine=state['engine'];model=state['model'];tails=engine.scheduler.active_requests
    complete=[dict(entry=r.real_entry,output_ids=r.real_committed) for r in engine.completed]
    censored=[dict(entry=r.real_entry,output_ids=r.real_committed) for r in tails]
    result=summarize_real(complete,censored,engine.rounds,engine.iterations,engine.elapsed,unit['batch'],len(workload['entries']))
    # Artifact compression, decoding and shared grading occur outside the measured engine window.
    from transformers import AutoTokenizer
    snapshot=PROJECT/'hf_cache/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['model_revision']
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    trace_dir=a.out/'target_supports';trace_dir.mkdir(exist_ok=True);records=[];grades=[];trace_rows=0
    for r in engine.completed+tails:
        ident=r.real_entry['observation_id']
        record=dict(entry=r.real_entry,output_ids=r.real_committed,finish_reason=r.real_finish)
        if not cfg['timing_only']:
            save_trace(trace_dir/(ident+'.npz'),r.real_trace);trace_rows+=len(r.real_trace)
            record.update(target_support_file=str(trace_dir/(ident+'.npz')),target_support_sha256=digest(trace_dir/(ident+'.npz')))
        elif r.real_trace:raise RuntimeError('Timing-only unexpectedly recorded target supports')
        if r in engine.completed:
            if cfg.get('graded',True):
                record['grade']=grade_completion(r.real_entry,r.real_committed,finish_reason=r.real_finish,tokenizer=tokenizer)
            else:
                # Ungraded workload (P6 E2): termination accounting only; no answer extraction.
                e=r.real_entry
                record['grade']=dict(observation_id=e['observation_id'],problem_id=e['problem_id'],dataset=e['dataset'],sample_idx=e['sample_idx'],
                    seed=e['seed'],total_tokens=len(r.real_committed),finished=r.real_finish=='eos',truncated=r.real_finish=='cap',
                    correct=None,extracted_answer=None,grade_method='ungraded')
            if r.real_entry['scored']:grades.append(record['grade'])
        records.append(record)
    (a.out/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (a.out/'rounds.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in engine.rounds))
    (a.out/'iterations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in engine.iterations))
    graded=cfg.get('graded',True);correct=lambda rows:sum(g['correct'] for g in rows) if graded else None
    accuracy=dict(correct=correct(grades),total=len(grades),by_dataset={})
    accuracy['fraction']=accuracy['correct']/accuracy['total'] if graded else None
    accuracy.update(cap=workload['sampling']['max_new_tokens'],truncated=sum(g['truncated'] for g in grades),
        eos_finished=sum(g['finished'] for g in grades),scope='Accuracy under the declared output cap; truncation-limited, report truncation counts')
    for dataset in sorted({g['dataset'] for g in grades}):
        subset=[g for g in grades if g['dataset']==dataset]
        accuracy['by_dataset'][dataset]=dict(correct=correct(subset),total=len(subset),
            truncated=sum(g['truncated'] for g in subset),eos_finished=sum(g['finished'] for g in subset))
    budget=model.budget
    result.update(unit=unit,configuration=cfg,fingerprint=plan['fingerprint'],accuracy=accuracy,
        trace_rows=trace_rows,records_sha256=digest(a.out/'records.jsonl'),integration_gate=state['gate'],
        q_sentinel=dict(status='disabled' if cfg['timing_only'] else ('PASS' if unit['mode']=='pillar' else 'not_applicable'),checked_request_rounds=engine.sampler.sentinel_rounds,
            policy='Independent pre-scatter warped q/token snapshots equal actual gathered rejection inputs bitwise; fresh role selection and actual packed module counts',
            packed_module_counts=state['packed_module_counts']),target_weights_unchanged=True,
        target_weight_content_fingerprint=fingerprint({n:v[-1] for n,v in model.target_weight_snapshot['parameters'].items()}),
        role_graph_banks=model.role_banks,kv_capacity=int(engine.kv_pool.capacity),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        charged_resources=dict(target_bytes=budget.target_bytes,packed_bytes=budget.packed_bytes,reserve_bytes=budget.reserve_bytes,total=budget.reserved_model_bytes),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__,cuda=torch.version.cuda,flashinfer=flashinfer.__version__,
        selection_checks=engine.selection_checks,last_selection_events=engine.selection_trace,
        diagnostic=cfg['diagnostic_cap'] is not None,correctness=cfg['correctness'])
    if not cfg['timing_only'] and trace_rows!=result['output_tokens']:raise RuntimeError('Emitted target-support coverage mismatch')
    result['timing_policy']=('Model setup/preflight excluded; same prefill/refill, sampler/RNG, rejection, EOS/cap and output bookkeeping included. '
        +('Expensive validation/support collection disabled; strict instrumented replay parity required.' if cfg['timing_only'] else 'Original instrumentation included.'))
    result['measurement_mode']=cfg['measurement_mode'];result['profile_components']=cfg['profile_components']
    result['draft_attention']=(None if unit['arm']=='bf16_full' else draft_attention if full_draft else
        dict(draft_attention='sparse_pillar_selection',budget_ratio=cfg['budget'],min_budget=cfg['min_budget']))
    result['capacity_check']=state['capacity'];result['cap_label']='cap '+str(workload['sampling']['max_new_tokens'])
    if cfg.get('budget_policy'):
        result['draft_attention']['budget_policy']=cfg['budget_policy']
    if cfg.get('refill_policy'):
        result['refill_policy']=cfg['refill_policy'];result['refill_events']=engine.refill_events
    # Instrumented runs recompute the reference warp for every warped row and the full-row draw for every sampled row (async asserts).
    result['fast_path_reference_checks']=dict(status='disabled' if cfg['timing_only'] else 'PASS',warped_rows=getattr(engine.sampler,'warp_reference_rows',0),
        sampled_rows=getattr(engine.sampler,'cdf_reference_rows',0))
    result['throughput_evidence']='diagnostic_profile_only' if cfg['profile_components'] else ('candidate_pending_seeded_parity' if cfg['timing_only'] else 'instrumented')
    result['q_sentinel']['policy']='DISABLED in timing-only mode' if cfg['timing_only'] else result['q_sentinel']['policy']
    atomic_json(a.out/'profile.json',engine.profile_summary)
    atomic_json(a.out/'result.json',result)


if __name__=='__main__':main()
