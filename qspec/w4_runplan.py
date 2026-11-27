"""CPU proof validation and matched aligned W4 experiment planning."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .w4_draft import reserve_w4_resources
from .sparsespec_check import fingerprint
from .sparsespec_build import PINS


def native_gate(path,shape,stride,project):
    path=Path(path).resolve();result=json.loads(path.read_text());plan_path=path.parent.parent/'plan.json'
    plan=json.loads(plan_path.read_text())
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt native reference plan')
    if result.get('status')!='kernel_gate_pass' or result.get('fingerprint')!=plan['fingerprint'] or result.get('configuration')!=plan['config']:
        raise ValueError('Native reference gate missing or inconsistent')
    unit=next((u for u in plan.get('units',[]) if u['name']==path.parent.name),None)
    if unit is None or unit.get('mode')!='kernel_smoke' or result.get('unit')!=unit:raise ValueError('Native reference unit identity differs')
    cfg=plan['config']
    if cfg.get('source_revisions')!=PINS:raise ValueError('Native reference source revision differs')
    required={'scripts/benchmark_native_scaling_worker.py','qspec/native_scaling.py','third_party/SparseSpec/serve/attention/backend.py'}
    if not required<=plan['source_hashes'].keys():raise ValueError('Native reference source inventory incomplete')
    if cfg['draft_capacity']!=512*1024 or cfg['verify_capacity']!=512*1024 or stride+1 not in result.get('verified_query_strides',[]):
        raise ValueError('Native capacity/query-stride variant was not gated')
    for key in ('num_hidden_layers','num_key_value_heads','num_attention_heads','head_dim','vocab_size'):
        if cfg['shape'][key]!=shape[key]:raise ValueError('Native reference model geometry differs')
    for name,sha in plan['source_hashes'].items():
        root=Path(project)/'code'
        if plan.get('source_inventory')=='producer_checkout_v1' and not name.startswith('third_party/'):
            root=Path(__file__).resolve().parents[1]
        if fingerprint((root/name).read_text())!=sha:raise ValueError(f'Native gate source changed:{name}')
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                plan_path=str(plan_path),plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),fingerprint=plan['fingerprint'])


def matched_units(batch,contexts,k,seed=20261123):
    if batch not in (8,16,32,64) or k not in (4,8,12) or not contexts or min(contexts)<256:
        raise ValueError('Unsupported initial aligned grid')
    return [dict(name=f'b{batch}_L{L}_{arm}',batch=batch,context=L,k=k,seed=seed+L+batch,
                 arm=arm,mode='full' if arm=='bf16_full' else 'pillar',scheduler='naive')
            for L in sorted(set(contexts)) for arm in ('bf16_full','bf16_sparse','w4_sparse')]


def budget_for(manifest,shape,batch,k,reserve_bytes):
    return reserve_w4_resources(manifest,shape,batch,k,mode='w4',reserve_bytes=reserve_bytes)


def select_window_rounds(events,start,end):
    """Select completed verifier events whose logical output interval is inside the window."""
    rows=[]
    for event in events:
        i=event['request_id']
        if not 0<=i<len(start):raise ValueError('Invalid request ID in verifier trace')
        if event['after_output']<=event['before_output'] or event['after_output']-event['before_output']!=len(event['appended']):
            raise ValueError('Invalid verifier output interval')
        if event['before_output']>=start[i] and event['after_output']<=end[i]:rows.append(event)
    return rows
