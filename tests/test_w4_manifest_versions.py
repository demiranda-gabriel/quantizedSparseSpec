"""V4 full-model proof loading, unchanged legacy semantics and fail-closed mixed schemas."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from safetensors.torch import load_file,save_file
from test_w4_draft import bundle,fp,sha,write
from qspec import w4_draft
from qspec.marlin_reference_v4 import POLICY,TOLERANCES,NUMERICAL_SEEDS,REGRESSIONS
from qspec.w4_manifest_versions import install_versioned_loader,load_manifest


@pytest.fixture
def v4_bundle(bundle):
    cfg=copy.deepcopy(bundle.plan['config']);cfg.update(model='CPU_fixture',proof_version=4,reference_policy=POLICY,
        tolerances=copy.deepcopy(TOLERANCES),numerical_seeds=list(NUMERICAL_SEEDS),regression_cases=list(REGRESSIONS),seed=20261123,
        legacy_default_bf16_gating=False,reference_tf32=False,reference_output_dtype='bfloat16')
    code=Path(__file__).resolve().parents[1]
    sources=['scripts/check_marlin_draft_v4.py','scripts/marlin_gate_worker_v4.py','qspec/marlin_reference_v4.py','qspec/marlin_gate.py']
    plan=dict(config=cfg,source_hashes={n:fp((code/n).read_text()) for n in sources});plan['fingerprint']=fp(plan)
    manifest=copy.deepcopy(bundle.manifest);manifest.update(plan_fingerprint=plan['fingerprint'],proof_version=4,reference_policy=POLICY)
    for layer in range(2):
        path=bundle.root/f'layer_{layer:03}'/'marlin_weights.safetensors';tensors=load_file(str(path))
        save_file(tensors,str(path),metadata=dict(layout=w4_draft.LAYOUT,plan_fingerprint=plan['fingerprint'],layer=str(layer)))
        artifact=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size);manifest['layers'][str(layer)]=artifact
        r=json.loads((path.parent/'result.json').read_text())
        r.update(proof_version=4,reference_policy=POLICY,fingerprint=plan['fingerprint'],configuration=cfg,artifact=artifact)
        for check in r['checks']:
            wanted={(row,seed,case) for row in cfg['rows'] for seed in (cfg['seed'],*NUMERICAL_SEEDS) for case in ('random','changed_input_graph')}
            for reg in REGRESSIONS:
                if reg['layer']==layer and reg['projection']==check['projection']:
                    wanted.update((reg['rows'],reg['seed'],case) for case in ('random','changed_input_graph'))
            check['output_checks']=[dict(rows=row,seed=seed,case=case,
                fp32_bf16_reference=dict(relative_l2=.001,max_scaled_error=.3),official_marlin=dict(relative_l2=0.,max_scaled_error=0.),
                official_bitwise=True,graph_eager_bitwise=case=='changed_input_graph',
                legacy_default_bf16_diagnostic=dict(relative_l2=.0026,max_scaled_error=1.3)) for row,seed,case in sorted(wanted)]
        write(path.parent/'result.json',r)
    write(bundle.root/'plan.json',plan);write(bundle.path,manifest)
    summary=dict(status='PASS',fingerprint=plan['fingerprint'],full_model_artifact=True,completed_layers=[0,1],proof_version=4,reference_policy=POLICY)
    write(bundle.root/'summary.json',summary)
    return SimpleNamespace(**vars(bundle),v4_plan=plan,v4_manifest=manifest)


def test_legacy_loader_semantics_and_constants_unchanged(bundle):
    original=copy.deepcopy(w4_draft.TOLERANCES)
    proof=load_manifest(bundle.path,bundle.model.config,(2,8))
    assert len(proof.layer_paths)==2 and w4_draft.TOLERANCES==original
    module=SimpleNamespace(load_manifest=w4_draft.load_manifest)
    once=install_versioned_loader(module);assert install_versioned_loader(module) is once
    assert module.load_manifest(bundle.path,bundle.model.config,(8,)).packed_bytes==proof.packed_bytes
    assert w4_draft.TOLERANCES==original


def test_all_v4_seeds_and_regressions_load_without_treating_as_legacy(v4_bundle):
    b=v4_bundle;proof=load_manifest(b.path,b.model.config,(2,8));assert len(proof.layer_paths)==2
    with pytest.raises(ValueError,match='tolerances'):w4_draft.load_manifest(b.path,b.model.config,(2,))
    assert 'dense_bf16' in w4_draft.TOLERANCES and 'fp32_bf16_reference' not in w4_draft.TOLERANCES


@pytest.mark.parametrize('mutation',['partial','mixed_version','mixed_policy','missing_layer'])
def test_partial_unknown_or_mixed_v4_manifests_reject(v4_bundle,mutation):
    b=v4_bundle;m=copy.deepcopy(b.v4_manifest)
    if mutation=='partial':m['full_model_artifact']=False
    elif mutation=='mixed_version':m['proof_version']=3
    elif mutation=='mixed_policy':m['reference_policy']='unapproved'
    else:m['layers'].pop('1')
    write(b.path,m)
    with pytest.raises(ValueError):load_manifest(b.path,b.model.config,(2,))


@pytest.mark.parametrize('mutation',['missing_seed','missing_regression','official_mismatch','graph_mismatch','new_reference_failure'])
def test_full_v4_numerical_coverage_and_bitwise_checks_remain_mandatory(v4_bundle,mutation):
    b=v4_bundle;path=b.root/'layer_001/result.json';r=json.loads(path.read_text())
    check=next(c for c in r['checks'] if c['projection']=='down_proj')
    if mutation=='missing_seed':check['output_checks']=[o for o in check['output_checks'] if o['seed']!=NUMERICAL_SEEDS[0]]
    elif mutation=='missing_regression':check['output_checks']=[o for o in check['output_checks'] if o['rows']!=256]
    elif mutation=='official_mismatch':check['output_checks'][0]['official_bitwise']=False
    elif mutation=='graph_mismatch':next(o for o in check['output_checks'] if o['case']=='changed_input_graph')['graph_eager_bitwise']=False
    else:check['output_checks'][0]['fp32_bf16_reference']['max_scaled_error']=1.001
    write(path,r)
    with pytest.raises(ValueError):load_manifest(b.path,b.model.config,(2,))


def test_v4_artifact_sha_and_requested_row_gate_preserved(v4_bundle):
    b=v4_bundle
    with pytest.raises(ValueError,match='row count'):load_manifest(b.path,b.model.config,(16,))
    path=b.root/'layer_000/marlin_weights.safetensors'
    with path.open('ab') as f:f.write(b'invalid')
    with pytest.raises(ValueError,match='changed'):load_manifest(b.path,b.model.config,(2,))
