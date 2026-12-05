"""GPU live producer with checked private VERIFY capture; no gate or timing claim."""
from __future__ import annotations
import argparse,json,sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.w4_overlay import digest
from qspec.sparsespec_check import fingerprint


def run(plan,out,attempt,max_seconds):
    import torch
    import serve.run as native
    import serve.model.w4_draft as artifact
    from qspec.w4_manifest_versions import install_versioned_loader
    from qspec.real_modes import ModeEngine
    from qspec_archive.path_conditioned import LiveDiagnostic,instrumented_step
    from qspec_archive.path_state import StorageLimit
    from scripts.diagnose_path_conditioned import summarize
    install_versioned_loader(artifact)
    cfg=plan['native_plan']['config'];unit=plan['source_result']['unit'];workload=json.loads(Path(cfg['workload_path']).read_text())
    if cfg['diagnostic_cap'] is not None:workload=dict(workload,sampling=dict(workload['sampling'],max_new_tokens=cfg['diagnostic_cap']))
    # Uncommitted cases have no immutable consumers; remove only our own interrupted scratch/evidence.
    for p in (out/'cases').glob('*'):
        if p.is_dir() and not (p/'result.json').exists():
            shutil.rmtree(p);j=out/'kv_journal'/p.name
            if j.exists():shutil.rmtree(j)
    scratch=out/'kv_journal/_working'
    if scratch.exists():shutil.rmtree(scratch)
    diagnostic=LiveDiagnostic(plan,out,attempt);state={};step=instrumented_step(ModeEngine.step)
    for case in diagnostic.cases:
        audit=out/f'attempt{case["attempt"]}_target_audit.json'
        if not audit.exists():raise ValueError('Prior attempt has unsealed target-byte audit; evidence retained, use a fresh root')
        proof=json.loads(audit.read_text())
        if proof['fingerprint']!=plan['fingerprint'] or not proof['target_weights_unchanged']:raise ValueError('Invalid prior target-byte audit')
    class Complete(Exception):pass
    optimized=plan.get('overhead',{})
    full_draft=plan['arm']=='w4_full'
    if full_draft:
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr
        from serve.request.request import Request
        from qspec.full_draft_cache import install_full_draft_attention
        install_full_draft_attention(PillarCachePtr,Request)
    class DiagnosticEngine(ModeEngine):
        def step(self,scheduler,prefill=False):
            roles={r.status.name for r in scheduler.active_requests};is_verify=roles=={'VERIFY'}
            if is_verify:self._diag_verify_ordinal=getattr(self,'_diag_verify_ordinal',0)+1
            self._diag_selected=is_verify and diagnostic.want([r.len_kv_cache-self.k for r in scheduler.active_requests])
            result=step(self,scheduler,prefill)
            if self._diag_selected and not optimized:
                diagnostic.check(self);self._diag_raw=None;self._diag_inputs=None
                if diagnostic.complete:raise Complete()
            return result
        def finish_iteration(self,scheduler,active,row,entered,metadata,ids,probs):
            newly=super().finish_iteration(scheduler,active,row,entered,metadata,ids,probs)
            # After VERIFY has published probabilities, before folded STALL consumes them.
            if optimized and self._diag_selected and row['phase']=='verify':
                diagnostic.check(self)
                self._diag_raw=None
                self._diag_inputs=None
                self._diag_selected=False
                if diagnostic.complete:raise Complete()
            return newly
    @torch.inference_mode()
    def controlled(model,pool,reqs,**kwargs):
        state['model']=model
        if pool.kv_cache_class.__name__!='PillarCachePtr':raise ValueError('Live diagnostic needs the original Pillar backend')
        actual=fingerprint({n:v[-1] for n,v in model.target_weight_snapshot['parameters'].items()})
        if actual!=plan['source_result']['target_weight_content_fingerprint']:raise ValueError('Live target bytes differ from source')
        target=sum(m.__class__.__name__=='PackedDraftLinear' for m in model.target.model.modules())
        draft=sum(m.__class__.__name__=='PackedDraftLinear' for m in model.draft.model.modules())
        if target or draft!=(4*cfg['shape']['num_hidden_layers'] if plan['arm'] in ('w4_sparse','w4_full') else 0):raise ValueError('Live packed weight roles differ')
        engine=DiagnosticEngine(model,pool,workload,plan['arm'],unit['batch'],unit['k'],kwargs,max_seconds,timing_only=False,
                                profile_components=False,alternate_budget=bool(cfg.get('budget_policy')),**optimized)
        state['engine']=engine;engine.run()
        raise Complete()
    native.run_spec_scheduler=controlled
    clip_length=(max(len(e['prompt_token_ids']) for e in workload['entries'])+16384+2*(unit['k']+1)
                 if optimized else cfg['shape']['max_position_embeddings'])
    error=None;storage=False;timed=False
    try:
        native.run_inference([],model_name=cfg['model'],max_batch_size=unit['batch'],tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=True,kv_cache='pillar',admit_policy='oracle',batch_policy='naive',chunk_size=cfg['prefill_query_cap']//unit['batch'],
            clip_length=clip_length,dtype='bfloat16',spec_stride=unit['k'],budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],
            temperature=cfg['sampling']['temperature'],result_dir=None,draft_weight_manifest=cfg['draft_manifest'],
            draft_weight_mode='w4' if plan['arm'] in ('w4_sparse','w4_full') else 'bf16_control',draft_reserve_bytes=unit['reserve_bytes'])
    except Complete:pass
    except StorageLimit as exc:storage=True;error=str(exc)
    except TimeoutError as exc:timed=True;error=str(exc)
    finally:
        diagnostic.close()
        if 'model' in state:
            artifact.assert_target_unchanged(state['model'].target.model,state['model'].target_weight_snapshot,True)
            atomic_json(out/f'attempt{attempt}_target_audit.json',dict(fingerprint=plan['fingerprint'],target_weights_unchanged=True))
    if storage:
        summarize(plan,out,status='INCOMPLETE',reason=error);atomic_json(out/'FAILED.json',dict(data_status='INCOMPLETE',reason='storage_budget',error=error));return
    if diagnostic.complete:summarize(plan,out);return
    if timed:
        summarize(plan,out,status='PAUSED',reason=error);atomic_json(out/'PAUSED.json',dict(reason='Live producer deadline; resume remaining strata with new attempt'));return
    summarize(plan,out,status='INCOMPLETE',reason='Producer completed before all strata quotas were met')
    atomic_json(out/'FAILED.json',dict(data_status='INCOMPLETE',reason='insufficient_live_strata',counts=diagnostic.counts,quotas=plan['strata']['quotas']))


def main():
    from qspec.sparsespec_build import assert_compute_node,source_revisions
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--attempt',type=int,required=True);p.add_argument('--max-seconds',type=int,default=2400);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text())
    if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt live diagnostic plan')
    for n,sha in plan['source_hashes'].items():
        if digest((Path(__file__).resolve().parents[1] if plan.get('overhead') else PROJECT/'code')/n)!=sha:raise ValueError('Changed path diagnostic source:'+n)
    for n,sha in plan['input_hashes'].items():
        if digest(n)!=sha:raise ValueError('Changed diagnostic input:'+n)
    cfg=plan['native_plan']['config']
    for n,sha in plan['native_plan']['source_hashes'].items():
        producer=Path(__file__).resolve().parents[1] if cfg.get('budget_policy') else PROJECT/'code'
        if fingerprint((producer/n).read_text())!=sha:raise ValueError('Changed producer source:'+n)
        if plan.get('overhead') and n.startswith('qspec/') and fingerprint((Path(__file__).resolve().parents[1]/n).read_text())!=sha:
            raise ValueError('Live engine differs from source producer:'+n)
    import serve.run as native
    if Path(native.__file__).resolve()!=Path(cfg['overlay_path'])/'serve/run.py':raise ValueError('Wrong producer overlay')
    for n,sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path'])/n)!=sha:raise ValueError('Changed producer overlay')
    for n,sha in cfg['marlin_proof_files'].items():
        if digest(n)!=sha:raise ValueError('Changed packed/resource proof')
    if source_revisions(PROJECT/'code/third_party')!=cfg['source_revisions']:raise ValueError('Changed native revisions')
    import torch,flashinfer
    if not __debug__ or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Assertions/SM80 required')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise ValueError('Wrong FlashInfer')
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN=cfg['draft_capacity'];PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN=cfg['verify_capacity']
    run(plan,a.out,a.attempt,a.max_seconds)


if __name__=='__main__':main()
