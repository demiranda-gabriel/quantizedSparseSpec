"""GPU live producer with checked private VERIFY capture; no gate or timing claim."""
from __future__ import annotations
import argparse,json,sys,shutil,time
from pathlib import Path
STARTED=time.perf_counter()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.w4_overlay import digest
from qspec.sparsespec_check import fingerprint


def run(plan,out,attempt,max_seconds):
    run_started=time.perf_counter()
    import torch
    import serve.run as native
    import serve.model.w4_draft as artifact
    from qspec.w4_manifest_versions import install_versioned_loader
    from qspec.real_modes import ModeEngine
    from qspec_archive.path_storage_projection import ProjectedDiagnostic as LiveDiagnostic
    from qspec_archive.path_conditioned import instrumented_step
    from qspec_archive.path_coverage import CoveragePool,assign_phase
    from qspec_archive.path_state import StorageLimit
    from scripts.diagnose_path_conditioned_v3 import summarize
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
    previous_attempts={case['attempt'] for case in diagnostic.cases}|{v['attempt'] for v in diagnostic.coverage.retired.values()}
    for previous in previous_attempts:
        audit=out/f'attempt{previous}_target_audit.json'
        if not audit.exists():raise ValueError('Prior attempt has unsealed target-byte audit; evidence retained, use a fresh root')
        proof=json.loads(audit.read_text())
        if proof['fingerprint']!=plan['fingerprint'] or not proof['target_weights_unchanged']:raise ValueError('Invalid prior target-byte audit')
    class Complete(Exception):pass
    class Exhausted(Exception):pass
    class DiagnosticEngine(ModeEngine):
        def deadline(self):
            if time.perf_counter()-run_started>max_seconds-90:raise TimeoutError('V2 total worker budget includes model setup; seal and resume')
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.pool=CoveragePool(self.workload['entries'],diagnostic)
        def retired(self,requests):
            super().retired(requests)
            for r in requests:diagnostic.retire(r)

        def step(self,scheduler,prefill=False):
            roles={r.status.name for r in scheduler.active_requests};is_verify=roles=={'VERIFY'}
            if is_verify:self._diag_verify_ordinal=getattr(self,'_diag_verify_ordinal',0)+1
            selection=diagnostic.coverage.choose(scheduler.active_requests) if is_verify else None
            self._diag_selected=selection is not None
            if selection is not None:
                assign_phase(self.kv_pool,selection);diagnostic.selection=selection
            result=step(self,scheduler,prefill)
            if self._diag_selected:
                diagnostic.check(self);self._diag_raw=None;self._diag_inputs=None
                if diagnostic.complete:raise Complete()
            counts,fill,phases,special=diagnostic.coverage.counts()
            if len(diagnostic.coverage.retired)==60 and (min(counts.values())==0 or special<20):raise Exhausted('Scored observations retired before mandatory focal/control coverage')
            return result
    @torch.inference_mode()
    def controlled(model,pool,reqs,**kwargs):
        state['model']=model
        if pool.kv_cache_class.__name__!='PillarCachePtr':raise ValueError('Live diagnostic needs the original Pillar backend')
        actual=fingerprint({n:v[-1] for n,v in model.target_weight_snapshot['parameters'].items()})
        if actual!=plan['source_result']['target_weight_content_fingerprint']:raise ValueError('Live target bytes differ from source')
        target=sum(m.__class__.__name__=='PackedDraftLinear' for m in model.target.model.modules())
        draft=sum(m.__class__.__name__=='PackedDraftLinear' for m in model.draft.model.modules())
        if target or draft!=(4*cfg['shape']['num_hidden_layers'] if plan['arm']=='w4_sparse' else 0):raise ValueError('Live packed weight roles differ')
        engine=DiagnosticEngine(model,pool,workload,plan['arm'],8,unit['k'],kwargs,max_seconds,timing_only=False,profile_components=False)
        state['engine']=engine;engine.run()
        raise Complete()
    native.run_spec_scheduler=controlled
    error=None;storage=False;timed=False;exhausted=False
    try:
        native.run_inference([],model_name=cfg['model'],max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=True,kv_cache='pillar',admit_policy='oracle',batch_policy='naive',chunk_size=32,
            clip_length=cfg['shape']['max_position_embeddings'],dtype='bfloat16',spec_stride=unit['k'],budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],
            temperature=cfg['sampling']['temperature'],result_dir=None,draft_weight_manifest=cfg['draft_manifest'],
            draft_weight_mode='w4' if plan['arm']=='w4_sparse' else 'bf16_control',draft_reserve_bytes=unit['reserve_bytes'])
    except Complete:pass
    except StorageLimit as exc:storage=True;error=str(exc)
    except TimeoutError as exc:timed=True;error=str(exc)
    except Exhausted as exc:exhausted=True;error=str(exc)
    finally:
        diagnostic.close()
        if 'model' in state:
            artifact.assert_target_unchanged(state['model'].target.model,state['model'].target_weight_snapshot,True)
            atomic_json(out/f'attempt{attempt}_target_audit.json',dict(fingerprint=plan['fingerprint'],target_weights_unchanged=True))
    if storage:
        summarize(plan,out,status='INCOMPLETE',reason=error);atomic_json(out/'FAILED.json',dict(data_status='INCOMPLETE',reason='storage_projection' if error.startswith('Storage projection') else 'storage_budget',error=error));return
    if diagnostic.complete:summarize(plan,out);return
    if timed:
        summarize(plan,out,status='PAUSED',reason=error);atomic_json(out/'PAUSED.json',dict(reason='Live producer deadline; resume remaining strata with new attempt'));return
    summarize(plan,out,status='INCOMPLETE',reason='Producer completed before all strata quotas were met')
    atomic_json(out/'FAILED.json',dict(data_status='INCOMPLETE',reason=error or 'insufficient_live_coverage',coverage=diagnostic.coverage.report()))


def main():
    from qspec.sparsespec_build import assert_compute_node,source_revisions
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--attempt',type=int,required=True);p.add_argument('--max-seconds',type=int,default=2400);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text())
    if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt live diagnostic plan')
    for n,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/n)!=sha:raise ValueError('Changed v2 diagnostic source:'+n)
    for n,sha in plan['input_hashes'].items():
        if digest(n)!=sha:raise ValueError('Changed diagnostic input:'+n)
    cfg=plan['native_plan']['config']
    for n,sha in plan['native_plan']['source_hashes'].items():
        if fingerprint((PROJECT/'code'/n).read_text())!=sha:raise ValueError('Changed producer source:'+n)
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
    run(plan,a.out,a.attempt,a.max_seconds-(time.perf_counter()-STARTED))


if __name__=='__main__':main()
