"""Explicit approved v4 proof schema; hardware packing and numerical constants are unchanged."""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
from .marlin_gate import TOLERANCES as LEGACY_TOLERANCES,passes,sha_file,stamp

POLICY='fp32_reconstructed_bf16_rounded_bf16_v4'
REFERENCE_KEY='fp32_bf16_reference'
TOLERANCES={REFERENCE_KEY:copy.deepcopy(LEGACY_TOLERANCES['dense_bf16']),
            'official_marlin':copy.deepcopy(LEGACY_TOLERANCES['official_marlin'])}
NUMERICAL_SEEDS=(20261124,20261125)
REGRESSIONS=(dict(layer=1,projection='down_proj',rows=256,seed=20261123),
             dict(layer=16,projection='down_proj',rows=32,seed=20261123))


def authoritative_reference(x,weight):
    """Approved arithmetic: literal BF16 operands -> TF32-off FP32 GEMM -> BF16 rounding."""
    import torch
    if x.dtype!=torch.bfloat16 or weight.dtype!=torch.bfloat16 or x.device!=weight.device:
        raise ValueError('Reference requires matching BF16 operands')
    old=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        return torch.mm(x.float(),weight.float().T).to(torch.bfloat16)
    finally:torch.backends.cuda.matmul.allow_tf32=old


def probe_evidence(project):
    project=Path(project);entries={}
    def metric_pass(m):
        # Probe records also contain index lists, values and bools; numerical limits use scalars.
        return passes({k:m[k] for k in ('relative_l2','max_scaled_error','max_abs','reference_rms')},LEGACY_TOLERANCES['dense_bf16'])
    for name,layer,rows in (('marlin8b_l1_down256_probe',1,256),('marlin8b_l16_down32_probe',16,32)):
        path=project/'results/P2'/name/'diagnostic.json';r=json.loads(path.read_text())
        if (r.get('status'),r.get('layer'),r.get('projection'),r.get('rows'))!=('DIAGNOSTIC_ONLY_NOT_A_GATE',layer,'down_proj',rows):
            raise ValueError('Wrong v4 prerequisite probe')
        if not all(r.get('exact_checks',{}).get(k) is True for k in ('dense_reconstruction','official_packed','official_scales')):
            raise ValueError('Probe exact repack prerequisite failed')
        if {c['case'] for c in r['cases']}!={'random','changed_input_graph'} or len(r['cases'])!=2:raise ValueError('Incomplete probe')
        for c in r['cases']:
            if c['raw_vs_official']['exact'] is not True or c['graph_vs_eager']['exact'] is not True:
                raise ValueError('Probe does not establish official/replay equivalence')
            if not metric_pass(c['raw_vs_fp32_rounded']):raise ValueError('Probe FP32 reference failed')
        changed=next(c for c in r['cases'] if c['case']=='changed_input_graph')
        if metric_pass(changed['raw_vs_default_bf16']) or metric_pass(changed['default_bf16_vs_fp32']):
            raise ValueError('Probe does not reproduce reference-precision failure')
        entries[str(path.resolve())]=dict(stamp=stamp(path),sha256=sha_file(path))
    return entries


def configure(plan,project):
    """Add all reference/evidence settings before recomputing the plan fingerprint."""
    cfg=plan['config'];cfg.update(proof_version=4,reference_policy=POLICY,tolerances=copy.deepcopy(TOLERANCES),
        numerical_seeds=list(NUMERICAL_SEEDS),regression_cases=list(REGRESSIONS),
        reference='TF32-off FP32 GEMM of exact reconstructed BF16 weights, rounded to BF16; default BF16 retained only as diagnostic/timing comparator',
        legacy_default_bf16_gating=False,reference_tf32=False,reference_output_dtype='bfloat16')
    if cfg['model']=='Qwen/Qwen3-8B':
        cfg['reference_probe_evidence']=probe_evidence(project)
        cfg['artifacts'].update(cfg['reference_probe_evidence'])
        failures=[Path(project)/'results/P2/marlin_gate_8b_all_dense_v2/layer_001/worker.log',
                  Path(project)/'results/P2/marlin_gate_8b_draftrows_v3/layer_016/worker.log']
        cfg['retained_legacy_failures']={str(p.resolve()):dict(stamp=stamp(p),sha256=sha_file(p)) for p in failures}
        cfg['artifacts'].update(cfg['retained_legacy_failures'])
    return plan


def validate_config(cfg):
    if cfg.get('proof_version')!=4 or cfg.get('reference_policy')!=POLICY or cfg.get('tolerances')!=TOLERANCES:
        raise ValueError('Wrong v4 policy/tolerances')
    if cfg.get('numerical_seeds')!=list(NUMERICAL_SEEDS) or cfg.get('regression_cases')!=list(REGRESSIONS):
        raise ValueError('Changed v4 seed/regression coverage')
    if cfg.get('legacy_default_bf16_gating') is not False or cfg.get('reference_tf32') is not False or cfg.get('reference_output_dtype')!='bfloat16':
        raise ValueError('Wrong v4 reference arithmetic')
    if cfg.get('model')=='Qwen/Qwen3-8B' and (len(cfg.get('reference_probe_evidence',{}))!=2 or len(cfg.get('retained_legacy_failures',{}))!=2):
        raise ValueError('Missing v4 prerequisite evidence')


def validate_layer(result,cfg):
    validate_config(cfg)
    if result.get('proof_version')!=4 or result.get('reference_policy')!=POLICY:raise ValueError('Layer proof version mismatch')
    if result.get('gate')!='PASS' or result.get('configuration')!=cfg:raise ValueError('Invalid v4 layer result')
    layer=result['layer'];checks=result['checks']
    if len(checks)!=4 or {c['projection'] for c in checks}!=set(cfg['layout']):raise ValueError('Incomplete v4 projection gates')
    for check in checks:
        name=check['projection'];desc=cfg['layout'][name]
        if (check['N'],check['K'])!=(desc['N'],desc['K']):raise ValueError('Wrong v4 projection geometry')
        if not all(check.get(k) is True for k in ('dense_weight_exact','official_packed_exact','code_round_trip_exact','scale_inverse_exact')):
            raise ValueError('Incomplete exact v4 gates')
        wanted={(row,seed,case) for row in cfg['rows'] for seed in (cfg['seed'],*cfg['numerical_seeds']) for case in ('random','changed_input_graph')}
        for reg in cfg['regression_cases']:
            if reg['layer']==layer and reg['projection']==name:
                wanted.update((reg['rows'],reg['seed'],case) for case in ('random','changed_input_graph'))
        outputs=check['output_checks'];keys=[(o['rows'],o['seed'],o['case']) for o in outputs]
        if len(keys)!=len(set(keys)) or set(keys)!=wanted:raise ValueError('Incomplete/duplicate v4 numerical coverage')
        for output in outputs:
            for reference,tol in TOLERANCES.items():
                m=output[reference]
                if not all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in m.values()) or not passes(m,tol):
                    raise ValueError('Failed saved v4 numerical reference')
            if output.get('official_bitwise') is not True or (output['case']=='changed_input_graph' and output.get('graph_eager_bitwise') is not True):
                raise ValueError('Missing v4 official/replay bitwise check')
            old=output.get('legacy_default_bf16_diagnostic')
            if not old or not all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in old.values()):
                raise ValueError('Missing/nonfinite legacy diagnostic')
    return True
