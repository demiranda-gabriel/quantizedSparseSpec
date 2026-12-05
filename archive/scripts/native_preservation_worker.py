"""GPU-only canonical frozen V1 teacher, per-block resumable and path-recorded."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.real_workload import fp
from qspec.w4_overlay import digest
from qspec.sparsespec_check import fingerprint
from qspec_archive.native_gate2 import check_policy


def run(plan,unit,out,max_seconds):
    import torch
    import serve.run as native
    import serve.model.w4_draft as artifact
    from qspec.w4_manifest_versions import install_versioned_loader
    from qspec_archive.native_gate2_reference import run_blocks
    install_versioned_loader(artifact)
    cfg=plan['native_plan']['config'];source=unit['source_result'];state={}
    class Complete(Exception):pass
    @torch.inference_mode()
    def controlled(model,pool,reqs,**kwargs):
        if pool.kv_cache_class.__name__!='FullCachePtr':raise ValueError('V1 reference requires the native full cache backend')
        actual=fingerprint({n:v[-1] for n,v in model.target_weight_snapshot['parameters'].items()})
        if actual!=source['target_weight_content_fingerprint']:raise ValueError('Reference target bytes differ from source')
        if any(m.__class__.__name__=='PackedDraftLinear' for m in model.target.model.modules()):raise ValueError('Packed reference target')
        state['reports'],state['complete']=run_blocks(plan,unit,out,model,pool,kwargs,max_seconds=max_seconds)
        artifact.assert_target_unchanged(model.target.model,model.target_weight_snapshot,True)
        raise Complete()
    native.run_base_scheduler=controlled
    try:
        native.run_inference([],model_name=cfg['model'],max_batch_size=8,tp_ranks=1,mem_fraction=cfg['mem_fraction'],
            cuda_graph=True,async_cpu=False,kv_cache='full',admit_policy='oracle',batch_policy='naive',chunk_size=32,
            clip_length=cfg['shape']['max_position_embeddings'],dtype='bfloat16',spec_stride=source['unit']['k'],
            budget_ratio=cfg['budget'],num_min_budget=cfg['min_budget'],temperature=cfg['sampling']['temperature'],result_dir=None,
            draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode='bf16_full',draft_reserve_bytes=source['unit']['reserve_bytes'])
    except Complete:pass
    else:raise RuntimeError('Canonical teacher boundary not reached')
    if not state['complete']:atomic_json(out/'PAUSED.json',dict(completed_blocks=len(state['reports']),reason='Whole-block budget'));return
    reports=state['reports'];checked=sum(r['checked_tokens'] for r in reports)
    if checked!=unit['expected_tokens']:raise ValueError('Gate2 unit missing emitted rows')
    report=dict(status='PASS' if all(r['status']=='PASS' for r in reports) else 'FAIL',unit=unit['name'],fingerprint=plan['fingerprint'],
        policy_fingerprint=plan['policy_fingerprint'],checked_tokens=checked,failed_tokens=sum(r['failed_tokens'] for r in reports),blocks=len(reports),
        max_total_variation=max(r['max_total_variation'] for r in reports),max_probability_error=max(r['max_probability_error'] for r in reports),
        target_weights_unchanged=True,hf_gate=unit['hf_report']['status'],scope='same-engine preservation, unchanged frozen V1; no HF-equivalence claim')
    atomic_json(out/'result.json',report);(out/'DONE').write_text('Unit measurement complete: '+report['status']+'\n')


def main():
    from qspec.sparsespec_build import assert_compute_node,source_revisions
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--unit',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-seconds',type=int,default=2100);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());unit=next(u for u in plan['units'] if u['name']==a.unit)
    if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt Gate2 plan')
    check_policy(dict(policy=plan['policy'],policy_fingerprint=plan['policy_fingerprint']))
    for n,sha in plan['source_hashes'].items():
        if digest(PROJECT/'code'/n)!=sha:raise ValueError('Changed Gate2 source:'+n)
    for n,sha in plan['input_hashes'].items():
        if digest(n)!=sha:raise ValueError('Changed Gate2 input:'+n)
    cfg=plan['native_plan']['config']
    for n,sha in plan['native_plan']['source_hashes'].items():
        if fingerprint((PROJECT/'code'/n).read_text())!=sha:raise ValueError('Changed source producer:'+n)
    for n,sha in cfg['overlay_files'].items():
        if digest(Path(cfg['overlay_path'])/n)!=sha:raise ValueError('Changed source overlay')
    for n,sha in cfg['marlin_proof_files'].items():
        if digest(n)!=sha:raise ValueError('Changed reference resource proof')
    if source_revisions(PROJECT/'code/third_party')!=cfg['source_revisions']:raise ValueError('Changed native revisions')
    import torch,flashinfer
    if not __debug__ or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Assertions and SM80 required')
    if not Path(flashinfer.__file__).resolve().is_relative_to(PROJECT/'code/third_party/flashinfer-ai'):raise ValueError('Wrong FlashInfer')
    run(plan,unit,a.out,a.max_seconds)


if __name__=='__main__':main()
