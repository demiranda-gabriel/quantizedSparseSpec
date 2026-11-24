"""Frozen-input specification for target-only numerical controls, not a gate."""
from __future__ import annotations
import copy
import numpy as np

PROBES=('882343a66f48548ad3f6','6b8755ba549c5b85b07a')
VARIANTS=('repeat0','repeat1','prefill_eager','prefill_graph256','neighbors_tokens',
          'bootstrap_fix1','bootstrap_fix2','dense9','phase1')


def specs(source_records,scenes):
    indexed={run:{r['entry']['observation_id']:r for r in records} for run,records in source_records.items()}
    first='aligned_real_1p7b_smoke_p29_fix1';second='aligned_real_1p7b_smoke_p29_fix2';out=[]
    for probe in PROBES:
        a=indexed[first][probe];b=indexed[second][probe]
        if a['entry']['prompt_token_ids']!=b['entry']['prompt_token_ids'] or a['output_ids'][:4]!=b['output_ids'][:4]:
            raise ValueError('Teacher probes must share the complete row4 conditioning prefix')
        group=scenes[first][probe]['prediction_scenes']['4']['group']
        ids=[probe]+[r['id'] for r in group if r['id']!=probe]
        if len(ids)!=8:raise ValueError('Fixed eight-row companion block required')
        rows=[dict(observation_id=ident,prompt=list(indexed[first][ident]['entry']['prompt_token_ids']),
            continuation=list(indexed[first][ident]['output_ids'][:4])) for ident in ids]
        if any(len(r['continuation'])!=4 for r in rows):raise ValueError('Need four known teacher input tokens per companion')
        for variant in VARIANTS:
            current=copy.deepcopy(rows)
            if variant=='neighbors_tokens':
                for r in current[1:]:r['prompt']=r['prompt'][-1:]+r['prompt'][:-1]
            bootstrap=None
            if variant.startswith('bootstrap_'):
                run=first if variant.endswith('fix1') else second
                sequence=scenes[run][probe]['prefill_scenes'];ids_boot=[r['id'] for r in sequence[0]['group']]
                bootstrap=dict(rows=[dict(observation_id=ident,prompt=list(indexed[run][ident]['entry']['prompt_token_ids'])) for ident in ids_boot],
                    initial_phase=sequence[0]['metadata_phase'],expected_steps=sequence,
                    scope='Combined original bootstrap composition/order/shapes/phase, using dense full-target cache backend')
            out.append(dict(key=probe+'_'+variant,probe=probe,variant=variant,rows=current,bootstrap=bootstrap,
                prefill_executor='eager' if variant=='prefill_eager' else 'graph256' if variant=='prefill_graph256' else 'auto',
                final_queries=9 if variant=='dense9' else 1,final_phase=1 if variant=='phase1' else 0,
                scope='Teacher-force fixed prefix; no generation, sparse selection, acceptance gate or speed claim'))
    return out


def input_suffix(row,queries):
    if queries==1:return row['continuation'][3:4],0
    if queries==9:return row['continuation']+[0]*5,3
    raise ValueError('Only one-query or nine-query control is specified')


def kv_difference(a,b):
    """BF16 bit patterns are portable uint16; compare matching logical KV prefixes."""
    if a.dtype!=np.uint16 or b.dtype!=np.uint16 or a.shape!=b.shape:raise ValueError('KV comparison geometry/dtype differs')
    af=(a.astype(np.uint32)<<16).view(np.float32);bf=(b.astype(np.uint32)<<16).view(np.float32)
    if not np.isfinite(af).all() or not np.isfinite(bf).all():raise ValueError('Nonfinite target KV in prefix control')
    return dict(bitwise_equal=bool(np.array_equal(a,b)),changed_elements=int((a!=b).sum()),
        max_abs=float(np.abs(af-bf).max()),by_layer=[dict(layer=i,changed_elements=int((a[i]!=b[i]).sum()),
            max_abs=float(np.abs(af[i]-bf[i]).max())) for i in range(a.shape[0])])
