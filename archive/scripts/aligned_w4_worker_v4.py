"""P2.9 v4 loader: execute frozen synthetic workload in an isolated8B integration overlay."""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.sparsespec_build import assert_compute_node
from qspec.sparsespec_check import fingerprint
from qspec.w4_overlay import digest
from qspec.w4_preflight import integration_preflight
from qspec.w4_runplan import native_gate,select_window_rounds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--unit',required=True);parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();assert_compute_node();plan=json.loads(a.plan.read_text());cfg=plan['config']
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt integration plan')
    unit=next(u for u in plan['units'] if u['name']==a.unit)
    overlay=Path(cfg['overlay_path'])
    for name,sha in cfg['overlay_files'].items():
        if digest(overlay/name)!=sha:raise ValueError('Changed integration overlay')
    for path,sha in cfg['marlin_proof_files'].items():
        if digest(path)!=sha:raise ValueError('Marlin GPU proof changed')
    proof=native_gate(cfg['native_gate']['path'],cfg['shape'],unit['k'],PROJECT)
    if proof!=cfg['native_gate']:raise ValueError('Native GPU proof changed')
    # PYTHONPATH places only this child's overlay ahead of the untouched native checkout.
    import serve.run as native
    import serve.model.w4_draft as w4_module
    from qspec.w4_manifest_versions import install_versioned_loader
    install_versioned_loader(w4_module)
    from serve.model.w4_draft import MarlinBackend,PackedDraftLinear,assert_target_unchanged,load_manifest
    from serve.request.request import Request
    from serve.request.kv_cache_ptr.pillar import PillarCachePtr
    from qspec.full_draft_cache import DRAFT_ATTENTION,install_full_draft_attention
    full_draft=unit['arm']=='w4_full'
    if full_draft!=(unit.get('draft_attention')==DRAFT_ATTENTION):raise ValueError('Unexpected draft attention identity')
    if full_draft:install_full_draft_attention(PillarCachePtr,Request)
    if Path(native.__file__).resolve()!=overlay/'serve/run.py':raise RuntimeError('Wrong native source tree')
    manifest=load_manifest(cfg['draft_manifest'],cfg['shape'],(unit['batch'],))
    if manifest.plan_fingerprint!=cfg['marlin_plan_fingerprint']:raise ValueError('Marlin GPU proof changed')
    MarlinBackend(manifest) # require live ABI even for matched BF16 controls
    from serve.scheduler.spec_scheduler import SpecScheduler
    state=dict(model=None,preflight=None,rounds=[])
    original_verify=SpecScheduler.verify_outputs
    def verify(self,request,output_token_ids,**kwargs):
        proposed=request.len_draft_probs;before=request.len_token_ids-request.len_input-proposed;kv_before=request.len_kv_cache
        result=original_verify(self,request,output_token_ids,**kwargs)
        after=request.len_token_ids-request.len_input
        if after!=before+len(output_token_ids) or request.len_kv_cache!=request.len_token_ids-1:
            raise AssertionError('Native pending-token cache invariant failed')
        if request.len_kv_cache!=kv_before-(proposed+1-len(output_token_ids)):
            raise AssertionError('Native rejected-suffix rollback length failed')
        if not 1<=len(output_token_ids)<=proposed+1 or any(t<0 for t in output_token_ids):raise AssertionError('Invalid native verifier output')
        state['rounds'].append(dict(request_id=int(request.request_id),proposed=int(proposed),appended=[int(t) for t in output_token_ids],
            before_output=int(before),after_output=int(after),kv_before=int(kv_before),kv_after=int(request.len_kv_cache)))
        return result
    SpecScheduler.verify_outputs=verify
    method='run_base_scheduler' if unit['mode']=='full' else 'run_spec_scheduler';original_run=getattr(native,method)
    def run(model,kv_pool,reqs,**kwargs):
        state['model']=model
        if model.budget.reserved_model_bytes!=cfg['nominal_model_bytes']:raise RuntimeError('Matched KV accounting differs')
        counts={role:sum(isinstance(module,PackedDraftLinear) for module in getattr(model,role).model.modules())
                for role in ('target','draft')}
        expected=4*cfg['shape']['num_hidden_layers'] if unit['arm'] in ('w4_sparse','w4_full') else 0
        if counts!=dict(target=0,draft=expected):raise ValueError('Unexpected packed projection role')
        state['packed_modules']=counts
        state['preflight']=integration_preflight(model,kv_pool,batch=unit['batch'],k=unit['k'],vocab=cfg['shape']['vocab_size'],seed=unit['seed'],cache_mode='pillar_full_draft' if full_draft else unit['mode'])
        return original_run(model,kv_pool,reqs,**kwargs)
    setattr(native,method,run)
    original_inference=native.run_inference
    def inference(*args,**kwargs):
        mode=dict(bf16_full='bf16_full',bf16_sparse='bf16_control',w4_sparse='w4',w4_full='w4')[unit['arm']]
        try:
            return original_inference(*args,**kwargs,draft_weight_manifest=cfg['draft_manifest'],draft_weight_mode=mode,draft_reserve_bytes=cfg['reserve_bytes'])
        finally:
            if state['model'] is not None:
                assert_target_unchanged(state['model'].target.model,state['model'].target_weight_snapshot,True)
    native.run_inference=inference
    source=Path(__file__).with_name('benchmark_native_scaling_worker.py')
    spec=importlib.util.spec_from_file_location('frozen_p2_workload',source);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    # The parent completion marker is published only after integration checks. Hard-kill/resume
    # cannot mistake a raw core result for a validated integration unit.
    original_argv=sys.argv[:];raw_out=a.out/'raw_window'
    sys.argv[sys.argv.index('--out')+1]=str(raw_out)
    try:core.main()
    finally:sys.argv=original_argv
    result=json.loads((raw_out/'result.json').read_text())
    if result['status'] in ('skipped_pool_capacity','skipped_index_capacity'):
        atomic_json(a.out/'result.json',result);return
    if result['status']!='measured':raise RuntimeError('Integration run did not produce a measured window')
    if not state['preflight'] or state['preflight']['status']!='PASS':raise RuntimeError('Local GPU integration preflight did not pass')
    events=select_window_rounds(state['rounds'],result['endpoint_slots']['start'],result['endpoint_slots']['end'])
    if len(events)!=result['rounds']:raise AssertionError('Round trace/window alignment differs')
    if events:
        proposals=sum(e['proposed'] for e in events);appended=sum(len(e['appended']) for e in events)
        if not math.isclose(appended/len(events),result['E_R']) or not math.isclose(proposals/len(events),result['mean_proposals']):raise AssertionError('Raw verifier ledger disagrees with summary')
        if appended!=result['logical_output_tokens']:raise AssertionError('Raw committed tokens differ from window endpoints')
    model=state['model'];budget=model.budget
    result.update(integration_gate=state['preflight'],raw_rounds=events,target_weights_unchanged=True,packed_modules=state['packed_modules'],
                  target_weight_content_fingerprint=fingerprint({name:value[-1] for name,value in model.target_weight_snapshot['parameters'].items()}),
                  role_graph_banks=model.role_banks,capture_memory=model.capture_memory,
                  charged_resources=dict(target_bytes=budget.target_bytes,packed_bytes=budget.packed_bytes,
                      reserve_bytes=budget.reserve_bytes,minimum_reserve_bytes=budget.minimum_reserve_bytes,
                      total=budget.reserved_model_bytes),
                  validation_scope='Throughput diagnostic after linear/native-kernel/local integration gates. Full native emitted-path/sampling exactness remains FAIL/untested; no equivalence claim.')
    atomic_json(a.out/'result.json',result)


if __name__=='__main__':main()
