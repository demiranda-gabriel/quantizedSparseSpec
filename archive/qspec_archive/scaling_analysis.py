"""Independent CPU reconstruction of P2 loop accounting and conditional k+2 diagnosis."""
from __future__ import annotations
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def require_close(a,b,label):
    if not isinstance(a,(int,float)) or not math.isfinite(a) or not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-8):
        raise ValueError(f'{label}: saved{a} != reconstructed{b}')


def finite_nonnegative(value,label):
    if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise ValueError(f'Invalid{label}:{value}')


def mean(xs):
    return statistics.mean(xs) if xs else None


def reconstruct(result):
    """Verify saved scalars against raw endpoint/loop records, without producer helpers."""
    u=result['unit'];b=u['batch'];rows=result['iteration_records'];seconds=result['engine_seconds']
    if not rows or not math.isfinite(seconds) or seconds<=0:raise ValueError('Empty/nonpositive window')
    endpoints=result['endpoint_slots'];start,end=endpoints['start'],endpoints['end']
    if len(start)!=b or len(end)!=b:raise ValueError('Incomplete endpoint batch')
    if any(type(x) is not int or x<0 for x in start+end):raise ValueError('Invalid endpoint slots')
    deltas=[y-x for x,y in zip(start,end)]
    if min(deltas)<0 or max(deltas)<=0:raise ValueError('No forward logical output progress')
    if deltas!=result['logical_output_tokens_per_request']:raise ValueError('Endpoint token deltas disagree')
    phase_rows=defaultdict(list);requests=Counter();query_count=captured=padded=forwards=0
    for row in rows:
        counts=row['request_phases']
        if set(counts)-{'NORMAL','DRAFT','VERIFY','STALL'} or any(type(x) is not int or x<0 for x in counts.values()):
            raise ValueError('Invalid request phase counts')
        if sum(counts.values())!=b:raise ValueError('Active batch changed')
        active={k for k,v in counts.items() if v}
        if active=={'NORMAL'}:phase='target' if u['mode']=='full' else 'normal'
        elif len(active)==1:phase=next(iter(active)).lower()
        else:phase='mixed'
        if phase!=row['phase']:raise ValueError('Incorrect pure/mixed phase label')
        q,c,p=(row[k] for k in ('forward_queries','captured_queries','padded_queries'))
        if any(type(x) is not int or x<0 for x in (q,c,p)) or c>q:raise ValueError('Invalid graph row counts')
        if q==0 and active!={'STALL'}:raise ValueError('Empty forward outside STALL')
        device=row['model_device_ms']
        if q and device is None:raise ValueError('Missing model event for forward')
        if not q and device is not None:raise ValueError('Device event on no-forward iteration')
        if device is not None:finite_nonnegative(device,'model event')
        finite_nonnegative(row['host_loop_ms'],'host loop time')
        if type(row['context_min']) is not int or type(row['context_max']) is not int or not 0<=row['context_min']<=row['context_max']:
            raise ValueError('Invalid context range')
        phase_rows[phase].append(row);requests.update(counts)
        query_count+=q;captured+=c;padded+=p;forwards+=bool(q)
    n=len(rows);tokens=sum(deltas);ms=seconds*1000;host_sum=sum(r['host_loop_ms'] for r in rows)
    if query_count<=0:raise ValueError('No forward queries in measurement window')
    if host_sum>ms+1e-6:raise ValueError('Disjoint host loop spans exceed window wall')
    for key,value in dict(iterations=n,model_forward_calls=forwards,stall_only_iterations=n-forwards,
                           logical_output_tokens=tokens,output_tokens_per_second=tokens/seconds,
                           milliseconds_per_engine_iteration=ms/n,forward_query_rows=query_count,
                           padded_query_rows=padded).items():require_close(result[key],value,key)
    require_close(result['graph_captured_query_fraction'],captured/query_count,'capture fraction')
    phase_summary={}
    for phase,rs in phase_rows.items():
        saved=result['phases'][phase]
        require_close(saved['iterations'],len(rs),'phase count');require_close(saved['fraction'],len(rs)/n,'phase fraction')
        host=[r['host_loop_ms'] for r in rs];device=[r['model_device_ms'] for r in rs if r['model_device_ms'] is not None]
        for name,values in (('host_loop_ms',host),('model_device_ms',device)):
            s=saved[name]
            require_close(s['n'],len(values),'phase sample count')
            for op,fn in (('mean',mean),('min',min),('max',max)):
                if values:require_close(s[op],fn(values),'phase statistic')
                elif s[op] is not None:raise ValueError('Nonempty phase statistic on no samples')
        phase_summary[phase]=dict(iterations=len(rs),fraction=len(rs)/n,
                                  mean_host_loop_ms=mean(host),mean_model_device_ms=mean(device))
    if set(result['phases'])!=set(phase_rows):raise ValueError('Extra phase aggregate')
    occupancy={name:count/(b*n) for name,count in requests.items()}
    if set(result['request_phase_fractions'])!=set(occupancy):raise ValueError('Phase occupancy keys differ')
    for name,value in occupancy.items():require_close(result['request_phase_fractions'][name],value,'request occupancy')
    contexts=[min(r['context_min'] for r in rows),max(r['context_max'] for r in rows)]
    if contexts!=result['context_range']:raise ValueError('Context aggregate disagrees')
    # The producer saves round aggregates, not raw verification outputs. Check identities only;
    # do not present these as an independent round-ledger or sampler audit.
    round_count=result['rounds'];R=result['E_R'];proposals=result['mean_proposals']
    if type(round_count) is not int or round_count<0:raise ValueError('Invalid round count')
    if round_count:
        if R is None or proposals is None or not 1<=R<=proposals+1 or not 0<proposals<=u['k']:
            raise ValueError('Invalid saved round aggregates')
        require_close(result['mean_accepted'],R-1,'accepted plus correction/bonus')
        require_close(result['proposal_acceptance'],(R-1)/proposals,'proposal acceptance')
    elif any(result[k] is not None for k in ('E_R','mean_proposals','mean_accepted','proposal_acceptance')):
        raise ValueError('Round statistics without rounds')
    return dict(unit=u,status='measured',engine_seconds=seconds,iterations=n,forward_calls=forwards,
                stall_only_iterations=n-forwards,mean_loop_ms=ms/n,output_tokens=tokens,output_tokens_per_second=tokens/seconds,
                output_slots_per_request_per_loop=tokens/(b*n),per_request_output_range=[min(deltas),max(deltas)],
                context_range=contexts,phase_summary=phase_summary,request_phase_fractions=occupancy,
                captured_fraction=captured/query_count,padded_fraction=padded/query_count,
                mean_model_device_ms_per_forward=mean([r['model_device_ms'] for r in rows if r['model_device_ms'] is not None]),
                wall_not_in_host_loop_spans_ms=ms-host_sum,
                rounds=round_count,E_R_saved=R,mean_proposals_saved=proposals,
                output_minus_saved_round_tokens=tokens-round_count*R if round_count else None,
                round_audit='Saved aggregates only; raw verification outputs/round ledger not exported by this producer.')


def acceptance_sensitivity(full,pillar,expected=(6.5,7.5)):
    """Conditional R sensitivity at fixed measured costs, not a reasoning-speed measurement.

    Use disjoint host-loop spans, not nested model CUDA events. Add the measured boundary
    remainder per loop so a balanced pure-phase cycle reproduces its engine wall exactly.
    Mixed scheduling has no isolated VERIFY/STALL cost: retain its observed mix explicitly.
    """
    k=pillar['unit']['k'];R=pillar['E_R_saved'];phases=pillar['phase_summary']
    eligible=R is not None and math.isclose(pillar['mean_proposals_saved'],k) and not pillar['request_phase_fractions'].get('NORMAL',0)
    common=dict(assumption='Fixed k and measured per-cell loop costs/phase mix, contexts, graph banks and async behavior; changing R can change these in a real workload. Synthetic timing, no quality/exactness claim.',
                k_plus_2=k+2,observed_R=R,observed_window_speedup=pillar['output_tokens_per_second']/full['output_tokens_per_second'])
    if not eligible:
        return dict(**common,method='unavailable',scenarios=[dict(R=x,speedup=None,reason='Not full-k steady request cycles') for x in expected])
    boundary=pillar['wall_not_in_host_loop_spans_ms']/pillar['iterations']
    if set(phases)=={'draft','verify','stall'}:
        costs={name:phases[name]['mean_host_loop_ms'] for name in ('draft','verify','stall')}
        cycle=k*costs['draft']+costs['verify']+costs['stall']+(k+2)*boundary
        model=dict(method='pure_phase_host_loop_cycle',phase_host_loop_ms=costs,
            phase_counts={name:phases[name]['iterations'] for name in phases},
            boundary_ms_per_loop=boundary,cycle_ms=cycle,
            equation='cycle_ms = k*draft_host_ms + verify_host_ms + stall_host_ms + (k+2)*boundary_ms_per_loop')
    else:
        cycle=(k+2)*pillar['mean_loop_ms']
        model=dict(method='fixed_observed_phase_mix',phase_host_loop_ms=None,cycle_ms=cycle,
            observed_phase_loop_fractions={name:row['fraction'] for name,row in phases.items()},
            equation='cycle_ms = (k+2)*observed_mean_loop_ms; pure verify/stall costs unavailable for mixed scheduling')
    if not math.isfinite(cycle) or cycle<=0:raise ValueError('Nonpositive conditional cycle cost')
    def scenario(x):
        if not math.isfinite(x) or not 1<=x<=k+1:
            return dict(R=x,speedup=None,reason='R must lie in [1,k+1]; this scenario is impossible at this k')
        return dict(R=x,speedup=x*full['mean_loop_ms']/(cycle*full['output_slots_per_request_per_loop']),
            conditional_tokens_per_second=pillar['unit']['batch']*x*1000/cycle)
    return dict(**common,**model,scenarios=[scenario(x) for x in expected],observed_R_at_fixed_cycle=scenario(R))


def analyze(plan,results):
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt plan')
    expected={u['name']:u for u in plan['units']}
    if len(expected)!=len(plan['units']):raise ValueError('Duplicate plan units')
    seen={};units=[]
    valid_skips={'skipped_pool_capacity','skipped_index_capacity','skipped_runtime_oom'}
    for result in results:
        name=result['unit']['name']
        if name in seen or name not in expected:raise ValueError('Unexpected/duplicate result')
        if result['unit']!=expected[name] or result['configuration']!=plan['config'] or result['fingerprint']!=plan['fingerprint']:
            raise ValueError('Mixed plan/config result')
        seen[name]=result
        if result['unit']['mode']=='kernel_smoke':
            if result['status']!='kernel_gate_pass':raise ValueError('Kernel reference gate not passed')
        elif result['status']=='measured':units.append(reconstruct(result))
        elif result['status'] in valid_skips:units.append(dict(unit=result['unit'],status=result['status']))
        else:raise ValueError('Unknown result status')
    gates=[u['name'] for u in plan['units'] if u['mode']=='kernel_smoke']
    if any(u['status']=='measured' for u in units) and (not gates or any(g not in seen for g in gates)):
        raise ValueError('Measured unit without completed kernel reference gate')
    full={(r['unit']['batch'],r['unit']['context']):r for r in units if r['status']=='measured' and r['unit']['mode']=='full'}
    pairs=[]
    for p in units:
        u=p['unit']
        if p['status']!='measured' or u['mode']!='pillar':continue
        f=full.get((u['batch'],u['context']))
        if not f:continue
        if u['seed']!=f['unit']['seed']:raise ValueError('Unmatched full/Pillar prompt seeds')
        # All arms use the same fraction, but also check actual device-derived pool capacity.
        raw_f=seen[f['unit']['name']].get('preflight');raw_p=seen[u['name']].get('preflight')
        if (raw_f is None)!=(raw_p is None):raise ValueError('Unmatched pool provenance')
        if raw_f is not None and any(raw_f[key]!=raw_p[key] for key in ('gpu_total_bytes','estimated_native_capacity','kv_bytes_per_token')):
            raise ValueError('Full/Pillar physical device or KV pool differs')
        rate_ratio=p['output_tokens_per_second']/f['output_tokens_per_second']
        loop_ratio=p['mean_loop_ms']/f['mean_loop_ms']
        exact=(p['output_slots_per_request_per_loop']/f['output_slots_per_request_per_loop'])/loop_ratio
        require_close(rate_ratio,exact,'exact output/loop speedup identity')
        R=p['E_R_saved'];k=u['k'];warnings=[]
        steady=None;threshold=None
        if R is not None and math.isclose(p['mean_proposals_saved'],k) and not p['request_phase_fractions'].get('NORMAL',0):
            threshold=R/((k+2)*f['output_slots_per_request_per_loop'])
            steady=threshold/loop_ratio
        else:warnings.append('Full-k steady-state approximation unavailable')
        warnings += ['One finite synthetic window, no independent-run uncertainty; no reasoning acceptance claim.',
                     'Window endpoints can cut cycles; round R is saved aggregate, not independently replayed.']
        if not math.isclose(f['output_slots_per_request_per_loop'],1.,rel_tol=1e-6,abs_tol=1e-6):
            warnings.append('Full output slots/request/loop differ from one; inspect boundary/pipeline accounting.')
        sensitivity=acceptance_sensitivity(f,p)
        scenario_values={str(row['R']):row['speedup'] for row in sensitivity['scenarios']}
        pairs.append(dict(batch=u['batch'],context=u['context'],k=k,scheduler=u['scheduler'],
                          measured_speedup=rate_ratio,exact_loop_identity_speedup=exact,
                          acceptance_sensitivity=sensitivity,
                          scenario_S_R6p5=scenario_values['6.5'],scenario_S_R7p5=scenario_values['7.5'],
                          full_ms_per_loop=f['mean_loop_ms'],pillar_ms_per_loop=p['mean_loop_ms'],loop_time_ratio=loop_ratio,
                          full_output_per_request_per_loop=f['output_slots_per_request_per_loop'],
                          pillar_output_per_request_per_loop=p['output_slots_per_request_per_loop'],
                          k_plus_2_steady_speedup=steady,k_plus_2_break_even_loop_ratio=threshold,
                          measured_minus_steady=rate_ratio-steady if steady is not None else None,
                          full_context_range=f['context_range'],pillar_context_range=p['context_range'],
                          request_occupancy=p['request_phase_fractions'],pillar_padding_fraction=p['padded_fraction'],
                          warnings=warnings))
    return dict(status='complete' if len(seen)==len(expected) else 'pending',plan_fingerprint=plan['fingerprint'],
                expected_units=len(expected),present_units=len(seen),
                coverage=[dict(unit=u,status=seen[u['name']]['status'] if u['name'] in seen else 'pending') for u in plan['units']],
                units=units,pairs=pairs,strict_correctness='FAIL unchanged',
                interpretation='Measured output/loop identity is exact for saved endpoints. k+2 is a conditional steady request-cycle approximation, not a replacement for measured rate. Model CUDA events are nested, not CPU-overhead attribution.')
