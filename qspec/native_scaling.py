"""CPU accounting for synthetic constant-active-batch native scaling windows."""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict


def prompt_ids(length, vocab_size, seed):
    rng = random.Random(seed)
    return [rng.randrange(100, vocab_size - 1000) for _ in range(length)]


def logical_output_slots(request):
    """Committed output slots, including the async pending slot but excluding draft suffix.

    Host may still hold a dummy for an already-produced device token. Counts are logical output
    slots, not a correctness/decoded-text measurement; endpoint differences cancel pending offsets.
    """
    return len(request.token_ids) - request.len_input - request.len_draft_probs


def requirements(batch, context, decode_tokens, warmup_tokens, k):
    if min(batch, context, decode_tokens, warmup_tokens, k) <= 0 or k > 12:
        raise ValueError('Positive sizes and k<=12 required')
    output_bound = warmup_tokens + decode_tokens + 2*(k+1) + 16
    return dict(output_bound=output_bound, tokens=batch*(context+output_bound+k+2))


def classify(counts, mode):
    active = {name for name, n in counts.items() if n}
    if active == {'NORMAL'}:
        return 'target' if mode == 'full' else 'normal'
    if len(active) == 1:
        return next(iter(active)).lower()
    return 'mixed'


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                min=min(values) if values else None, max=max(values) if values else None)


def summarize_window(unit, iterations, engine_seconds, start_slots, end_slots, rounds, batch):
    if not iterations or not math.isfinite(engine_seconds) or engine_seconds <= 0:
        raise ValueError('Positive complete measurement window required')
    if len(start_slots) != batch or len(end_slots) != batch:
        raise ValueError('Incomplete endpoint batch')
    emitted = [end-start for start, end in zip(start_slots, end_slots)]
    if min(emitted) < 0 or not any(emitted):
        raise ValueError('Invalid logical output-slot accounting')
    groups = defaultdict(list)
    requests = Counter()
    for row in iterations:
        if sum(row['request_phases'].values()) != batch:
            raise ValueError('Active batch changed')
        if row['forward_queries'] < 0 or row['captured_queries'] > row['forward_queries']:
            raise ValueError('Invalid query accounting')
        groups[row['phase']].append(row)
        requests.update(row['request_phases'])
    phase_summary = {phase: dict(iterations=len(rows), fraction=len(rows)/len(iterations),
                                 host_loop_ms=stats([r['host_loop_ms'] for r in rows]),
                                 model_device_ms=stats([r['model_device_ms'] for r in rows if r['model_device_ms'] is not None]))
                     for phase, rows in groups.items()}
    proposed = sum(r['proposed'] for r in rounds)
    appended = sum(r['appended'] for r in rounds)
    total_queries = sum(r['forward_queries'] for r in iterations)
    return dict(unit=unit, status='measured', iterations=len(iterations), engine_seconds=engine_seconds,
                milliseconds_per_engine_iteration=1000*engine_seconds/len(iterations),
                model_forward_calls=sum(r['forward_queries'] > 0 for r in iterations),
                stall_only_iterations=sum(r['forward_queries'] == 0 for r in iterations),
                logical_output_tokens=sum(emitted), logical_output_tokens_per_request=emitted,
                output_tokens_per_second=sum(emitted)/engine_seconds,
                phases=phase_summary, request_phase_fractions={k: v/(batch*len(iterations)) for k,v in requests.items()},
                rounds=len(rounds), mean_proposals=proposed/len(rounds) if rounds else None,
                mean_accepted=(appended-len(rounds))/len(rounds) if rounds else None,
                E_R=appended/len(rounds) if rounds else None,
                proposal_acceptance=(appended-len(rounds))/proposed if proposed else None,
                forward_query_rows=total_queries,
                graph_captured_query_fraction=sum(r['captured_queries'] for r in iterations)/total_queries if total_queries else None,
                padded_query_rows=sum(r['padded_queries'] for r in iterations),
                context_range=[min(r['context_min'] for r in iterations),max(r['context_max'] for r in iterations)],
                endpoint_slots=dict(start=start_slots,end=end_slots),
                timing_scope='One CUDA synchronization at each window boundary; per-forward CUDA events resolved only at end. Host phase spans may include waits on earlier work; model events are nested, not additive.',
                output_scope='Logical committed output slots including async pending slot, excluding provisional draft suffix; no EOS, quality, or exactness claim. Fastest request adds the requested N slots; all requests stay active.')


def paired_summary(results):
    full = {(r['unit']['batch'], r['unit']['context']):r for r in results if r['status']=='measured' and r['unit']['mode']=='full'}
    rows = []
    for r in results:
        u=r['unit']
        if r['status']!='measured' or u['mode']!='pillar':
            continue
        f=full.get((u['batch'],u['context']))
        if f:
            rows.append(dict(batch=u['batch'],context=u['context'],k=u['k'],scheduler=u['scheduler'],
                             full_ms_per_iteration=f['milliseconds_per_engine_iteration'],
                             pillar_ms_per_iteration=r['milliseconds_per_engine_iteration'],
                             full_output_tokens_per_second=f['output_tokens_per_second'],
                             pillar_output_tokens_per_second=r['output_tokens_per_second'],
                             observed_ratio=r['output_tokens_per_second']/f['output_tokens_per_second'],
                             E_R=r['E_R'],scope='Synthetic window, same initial prompts; emitted trajectories/context ranges can differ.'))
    return rows
