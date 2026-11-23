"""V4 reference arithmetic, exact coverage and legacy-proof isolation on CPU."""
import copy
import importlib.util
import json
from pathlib import Path
import pytest
import torch
from qspec.marlin_gate import TOLERANCES as LEGACY
from qspec.marlin_reference_v4 import (POLICY,REFERENCE_KEY,TOLERANCES,NUMERICAL_SEEDS,REGRESSIONS,
    authoritative_reference,validate_config,validate_layer,probe_evidence)


def fixture(layer=0):
    cfg=dict(model='CPU_fixture',proof_version=4,reference_policy=POLICY,tolerances=copy.deepcopy(TOLERANCES),
        numerical_seeds=list(NUMERICAL_SEEDS),regression_cases=list(REGRESSIONS),rows=[8],seed=20261123,
        legacy_default_bf16_gating=False,reference_tf32=False,reference_output_dtype='bfloat16',
        layout={n:dict(N=64,K=128) for n in ('wqkv','o_proj','w12','down_proj')})
    checks=[]
    for name,desc in cfg['layout'].items():
        wanted={(8,seed,case) for seed in (cfg['seed'],*NUMERICAL_SEEDS) for case in ('random','changed_input_graph')}
        for reg in REGRESSIONS:
            if reg['layer']==layer and reg['projection']==name:wanted.update((reg['rows'],reg['seed'],case) for case in ('random','changed_input_graph'))
        outputs=[dict(rows=row,seed=seed,case=case,fp32_bf16_reference=dict(relative_l2=.001,max_scaled_error=.5),
            official_marlin=dict(relative_l2=0.,max_scaled_error=0.),official_bitwise=True,
            graph_eager_bitwise=True if case=='changed_input_graph' else None,
            legacy_default_bf16_diagnostic=dict(relative_l2=.0026,max_scaled_error=1.3)) for row,seed,case in wanted]
        checks.append(dict(projection=name,**desc,dense_weight_exact=True,official_packed_exact=True,
            code_round_trip_exact=True,scale_inverse_exact=True,output_checks=outputs))
    result=dict(proof_version=4,reference_policy=POLICY,gate='PASS',configuration=cfg,layer=layer,checks=checks)
    return cfg,result


def test_reference_accumulates_before_bf16_rounding_and_preserves_flag():
    x=torch.tensor([[256.,1.,-256.]],dtype=torch.bfloat16);w=torch.tensor([[1.,.25,1.]],dtype=torch.bfloat16)
    old=torch.backends.cuda.matmul.allow_tf32
    assert authoritative_reference(x,w).item()==.25
    assert torch.backends.cuda.matmul.allow_tf32==old
    with pytest.raises(ValueError):authoritative_reference(x.float(),w)


def test_unchanged_numbers_new_schema_and_nongating_legacy_failure():
    cfg,r=fixture();assert TOLERANCES[REFERENCE_KEY]==LEGACY['dense_bf16'] and TOLERANCES['official_marlin']==LEGACY['official_marlin']
    assert TOLERANCES!=LEGACY and validate_layer(r,cfg)
    r['checks'][0]['output_checks'][0][REFERENCE_KEY]['max_scaled_error']=1.01
    with pytest.raises(ValueError,match='numerical reference'):validate_layer(r,cfg)


@pytest.mark.parametrize('key,value',[('reference_policy','legacy'),('reference_tf32',True),('legacy_default_bf16_gating',True),('reference_output_dtype','float32')])
def test_changed_approved_policy_rejects(key,value):
    cfg,_=fixture();cfg[key]=value
    with pytest.raises(ValueError):validate_config(cfg)


@pytest.mark.parametrize('layer,row',[(1,256),(16,32)])
def test_mandatory_old_failure_regressions_cannot_be_dropped(layer,row):
    cfg,r=fixture(layer);assert validate_layer(r,cfg)
    check=next(c for c in r['checks'] if c['projection']=='down_proj')
    check['output_checks']=[o for o in check['output_checks'] if o['rows']!=row]
    with pytest.raises(ValueError,match='coverage'):validate_layer(r,cfg)


def test_missing_seed_or_bitwise_official_check_cannot_pass():
    cfg,r=fixture();r['checks'][0]['output_checks'].pop()
    with pytest.raises(ValueError,match='coverage'):validate_layer(r,cfg)
    cfg,r=fixture();r['checks'][0]['output_checks'][0]['official_bitwise']=False
    with pytest.raises(ValueError,match='bitwise'):validate_layer(r,cfg)


def test_prerequisite_probe_metrics_handle_indices_and_reject_bad_reference(tmp_path):
    def metrics(scaled):return dict(relative_l2=.0026,max_scaled_error=scaled,max_abs=.25,reference_rms=2.,worst_index=[1,2],exact=False)
    paths=[]
    for name,layer,rows in (('marlin8b_l1_down256_probe',1,256),('marlin8b_l16_down32_probe',16,32)):
        path=tmp_path/'results/P2'/name/'diagnostic.json';path.parent.mkdir(parents=True)
        r=dict(status='DIAGNOSTIC_ONLY_NOT_A_GATE',layer=layer,projection='down_proj',rows=rows,
            exact_checks=dict(dense_reconstruction=True,official_packed=True,official_scales=True),cases=[])
        for case in ('random','changed_input_graph'):
            r['cases'].append(dict(case=case,raw_vs_official=dict(exact=True),graph_vs_eager=dict(exact=True),
                raw_vs_fp32_rounded=metrics(.27),raw_vs_default_bf16=metrics(1.29),default_bf16_vs_fp32=metrics(1.32)))
        path.write_text(json.dumps(r));paths.append(path)
    proof=probe_evidence(tmp_path)
    assert len(proof)==2 and all(len(v['sha256'])==64 for v in proof.values())
    bad=json.loads(paths[1].read_text());bad['cases'][0]['raw_vs_fp32_rounded']['max_scaled_error']=1.1
    paths[1].write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='FP32 reference failed'):probe_evidence(tmp_path)
