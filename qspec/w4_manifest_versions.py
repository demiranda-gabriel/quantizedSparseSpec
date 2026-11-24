"""Version-aware manifest validation without changing frozen legacy producers.

V4 uses the same artifact/ABI/layout/exact checks as the legacy validator plus
all approved v4 seeds, regressions and bitwise checks. No v4 proof is relabeled
as a legacy BF16-reference proof. Installation changes only process-local hooks.
"""
from __future__ import annotations
import inspect
import json
from pathlib import Path
import textwrap
from .marlin_reference_v4 import POLICY,TOLERANCES,validate_config,validate_layer


def versioned_loader(legacy):
    """Bind to either qspec or the isolated serve module's existing ABI validator."""
    if getattr(legacy,'supports_v4',False):return legacy
    source=textwrap.dedent(inspect.getsource(legacy))
    old="if c.get('rows')==row and c.get('case')==case"
    if source.count(old)!=1:raise ValueError('Legacy common validator changed; review v4 adapter')
    # Legacy proofs have one numerical case per row. V4 has three seeds; the
    # common check uses the primary seed, while validate_layer gates ALL seeds.
    source=source.replace(old,old+" and c.get('seed')==cfg['seed']")
    namespace=dict(legacy.__globals__,TOLERANCES=TOLERANCES);local={}
    exec(compile(source,'<v4 common artifact validator>','exec'),namespace,local)
    common=local['load_manifest'];sha=namespace['_sha'];fp=namespace['_fp']
    def load(path,config,required_rows):
        path=Path(path).resolve();root=path.parent
        m=json.loads(path.read_text());plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
        cfg=plan['config'];versions=(m.get('proof_version'),cfg.get('proof_version'),summary.get('proof_version'))
        if versions==(None,None,None):
            if any('reference_policy' in x for x in (m,cfg,summary)):raise ValueError('Unversioned reference-policy proof')
            return legacy(path,config,required_rows)
        if versions!=(4,4,4):raise ValueError('Unknown/mixed Marlin proof versions')
        if m.get('reference_policy')!=POLICY or summary.get('reference_policy')!=POLICY:raise ValueError('Mixed v4 reference policies')
        validate_config(cfg)
        if fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan.get('fingerprint'):raise ValueError('Corrupt v4 plan')
        if summary.get('status')!='PASS' or not summary.get('full_model_artifact') or not m.get('full_model_artifact'):
            raise ValueError('Full v4 GPU gate has not passed; partial layers cannot integrate')
        required_sources={'scripts/check_marlin_draft_v4.py','scripts/marlin_gate_worker_v4.py',
            'qspec/marlin_reference_v4.py','qspec/marlin_gate.py'}
        if not required_sources<=plan['source_hashes'].keys():raise ValueError('Missing v4 proof source inventory')
        code=Path(__file__).resolve().parents[1]
        for name,value in plan['source_hashes'].items():
            if fp((code/name).read_text())!=value:raise ValueError('Changed v4 proof source:'+name)
        if cfg.get('model')=='Qwen/Qwen3-8B':
            for group in ('reference_probe_evidence','retained_legacy_failures'):
                for name,evidence in cfg[group].items():
                    if sha(name)!=evidence['sha256']:raise ValueError('Changed retained v4 prerequisite evidence')
            if summary.get('retained_legacy_failures')!=cfg['retained_legacy_failures']:raise ValueError('Summary lost retained legacy failures')
        expected=range(int(namespace['_value'](config,'num_hidden_layers','num_layers')))
        if set(m['layers'])!={str(i) for i in expected}:raise ValueError('Missing full v4 layer coverage')
        for i in expected:
            result=json.loads((Path(m['layers'][str(i)]['path']).parent/'result.json').read_text())
            validate_layer(result,cfg)
        return common(path,config,required_rows)
    load.supports_v4=True
    return load


def install_versioned_loader(module):
    module.load_manifest=versioned_loader(module.load_manifest)
    return module.load_manifest


def load_manifest(path,config,required_rows):
    from . import w4_draft
    return versioned_loader(w4_draft.load_manifest)(path,config,required_rows)
