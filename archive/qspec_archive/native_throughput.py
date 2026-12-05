"""CPU-safe planning/accounting for a native graph/async throughput-only variant."""
from __future__ import annotations
import copy,math
from qspec.sparsespec_check import fingerprint


def graph_counters(model):
    """Graph bucket sizes are NumPy scalars; snapshot only native JSON integers."""
    return {name:int(getattr(model,name)) for name in
            ('num_total_tokens','num_captured_tokens','num_padded_tokens')}


def make_plan(parent, *, parent_path, source_hashes, execution='graph-async', sampler='warped', suite='all', mem_fraction=.85):
    if execution not in ('graph-async','eager') or sampler not in ('warped','native') or suite not in ('all','greedy','sampled'):
        raise ValueError('Unknown throughput variant')
    if parent['config']['batch']!=8:raise ValueError('Matched cohort requires original requested batch8')
    if not math.isfinite(mem_fraction) or not 0<mem_fraction<1:raise ValueError('mem_fraction must be finite and between0 and1')
    chosen=[copy.deepcopy(u) for u in parent['units'] if len(u['inputs'])==8 and (suite=='all' or u['suite']==suite)]
    units=sorted(chosen,key=lambda u:(u['suite'],u['name'].rsplit('_',1)[1],u['mode']!='full'))
    if not units:raise ValueError('No complete eight-input cohort')
    for u in units:
        peer=next((x for x in units if x['suite']==u['suite'] and x['mode']!=u['mode'] and x['name'].rsplit('_',1)[1]==u['name'].rsplit('_',1)[1]),None)
        if peer is None or peer['inputs']!=u['inputs'] or peer['seed']!=u['seed']:raise ValueError('Unpaired native cohort')
    cfg=copy.deepcopy(parent['config']);cfg['parent_code_commit']=cfg.pop('code_commit',None);cfg['parent_source_hashes']=cfg.pop('source_hashes',{});cfg.update(cuda_graph=execution=='graph-async',async_cpu=execution=='graph-async',
        sampler_backend=sampler,throughput_only=True,assertions_enabled=True,mem_fraction=mem_fraction,
        native_scheduler='greedy mixed phases, lazy oracle admission',chunk_size=256)
    if sampler=='native':cfg.update(top_k=0,top_p=1.,sampler='upstream fused sampler; native temperature distribution')
    plan=dict(parent_plan=parent_path,parent_fingerprint=parent['fingerprint'],config=cfg,units=units,
        source_hashes=source_hashes,execution=execution,
        label='production-config native throughput, correctness strict FAIL as before' if execution=='graph-async' else 'eager native throughput-only control, correctness strict FAIL as before',
        scope=f'Graph/async flags match authors; b8/oracle/memory fraction{mem_fraction:g}/min128/assertions and project cohort differ. Warped sampler preserves project target; optional native sampler changes sampled target. No upstream edits, no correctness/quality sign-off.')
    plan['fingerprint']=fingerprint(plan);return plan


def summarize(plan, results):
    expected={u['name']:u for u in plan['units']};by_name={}
    for r in results:
        name=r['unit']['name']
        if name in by_name or name not in expected or r['unit']!=expected[name] or r['fingerprint']!=plan['fingerprint']:
            raise ValueError('Incompatible/duplicate throughput result')
        if not math.isfinite(r['engine_seconds']) or r['engine_seconds']<=0:raise ValueError('Nonpositive engine time')
        by_name[name]=r
    pairs=[]
    for u in plan['units']:
        if u['mode']!='full':continue
        suffix=u['name'].rsplit('_',1)[1];peer=f"{u['suite']}_pillar_{suffix}"
        if u['name'] not in by_name or peer not in by_name:continue
        f,s=by_name[u['name']],by_name[peer]
        ft=sum(x['total_tokens'] for x in f['records'])/f['engine_seconds'];st=sum(x['total_tokens'] for x in s['records'])/s['engine_seconds']
        pairs.append(dict(suite=u['suite'],chunk=suffix,full_tokens_per_second=ft,pillar_tokens_per_second=st,
            observed_ratio=st/ft if ft else None,full_engine_seconds=f['engine_seconds'],pillar_engine_seconds=s['engine_seconds'],
            full_tokens=sum(x['total_tokens'] for x in f['records']),pillar_tokens=sum(x['total_tokens'] for x in s['records'])))
    groups=[]
    for suite in ('greedy','sampled'):
        ps=[p for p in pairs if p['suite']==suite]
        if not ps:continue
        ft=sum(x['full_tokens'] for x in ps)/sum(x['full_engine_seconds'] for x in ps)
        st=sum(x['pillar_tokens'] for x in ps)/sum(x['pillar_engine_seconds'] for x in ps)
        groups.append(dict(suite=suite,paired_chunks=[x['chunk'] for x in ps],prompts_per_mode=8*len(ps),
            full_tokens_per_second=ft,pillar_tokens_per_second=st,observed_ratio=st/ft if ft else None))
    return dict(label=plan['label'],status='complete' if len(by_name)==len(expected) else 'pending',
        completed_units=list(by_name),expected_units=len(expected),pairs=pairs,aggregates=groups,
        strict_correctness='FAIL unchanged; throughput-only run provides no new correctness gate',
        scope=plan['scope'],configuration=plan['config'])
