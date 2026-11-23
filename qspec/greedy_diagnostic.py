"""CPU-only same-prefix greedy replay planning and logit comparison; never waives a gate."""
from __future__ import annotations
import math
import numpy as np


def logit_info(vector,dtype,full_token,sparse_token):
    v=np.asarray(vector,dtype=np.float32)
    if v.ndim!=1 or not np.isfinite(v).all():raise ValueError('Finite1D raw logits required')
    # Stable smallest-token tie breaking, matching the adapter's argmax.
    ids=np.lexsort((np.arange(len(v)),-v))[:8];best=int(np.argmax(v));top=float(v[best])
    eps={'torch.bfloat16':2**-7,'torch.float16':2**-10,'torch.float32':2**-23}.get(dtype)
    ulp=eps*2**math.floor(math.log2(abs(top))) if eps and top else None
    return dict(dtype=dtype,argmax=best,top_ids=ids.tolist(),top_logits=v[ids].astype(float).tolist(),
        top2_margin=float(v[ids[0]]-v[ids[1]]),ties_at_max=int(np.sum(v==v.max())),top_logit_ulp=ulp,
        full_token=full_token,sparse_token=sparse_token,full_token_logit=float(v[full_token]),
        sparse_token_logit=float(v[sparse_token]))


def query_rows(metadata,requests):
    """Map every raw-logit row to the next GENERATED token position and its conditioning prefix."""
    rows=[]
    for i,req in enumerate(requests):
        start,end=int(metadata['token_indptr'][i]),int(metadata['token_indptr'][i+1])
        offset=int(metadata['pos_offsets'][i])
        for j in range(end-start):
            rows.append(dict(request=req,flat_row=start+j,local_row=j,
                             generated_index=offset+j+1-req.len_input))
    return rows


def delta(a,b):
    x=np.asarray(a,dtype=np.float32)-np.asarray(b,dtype=np.float32)
    return dict(max_abs=float(np.max(np.abs(x))),rms=float(np.sqrt(np.mean(x.astype(float)**2))))


def compare_records(full,sparse,full_vec,sparse_vec,control=None,control_vec=None):
    out=dict(strict_gate='FAIL (unchanged)',classification='unresolved',
             full=full,sparse=sparse,control=control)
    if full.get('status')!='captured' or sparse.get('status')!='captured':return out
    if not full['original_prefix_matches'] or not sparse['original_prefix_matches']:
        out['classification']='replay_prefix_not_reproduced';return out
    if not full['original_emission_matches'] or not sparse['original_emission_matches']:
        out['classification']='original_emission_not_reproduced';return out
    if full['emitted_token']!=full['argmax'] or sparse['emitted_token']!=sparse['argmax']:
        out['classification']='emitted_token_not_dense_target_argmax';return out
    out['logit_delta']=delta(full_vec,sparse_vec)
    ulps=[r['top_logit_ulp'] for r in (full,sparse) if r['top_logit_ulp'] is not None]
    scale=max([.01,*ulps]);out['reported_rounding_scale']=scale
    out['near_margin_candidate']=max(full['top2_margin'],sparse['top2_margin'])<=2*scale
    # This is evidence triage, NOT a posthoc numeric exception or correctness PASS.
    out['classification']='near_margin_candidate_requires_calibration' if out['near_margin_candidate'] else 'large_margin_requires_cache_or_numerical_error_investigation'
    if control and control.get('status')=='captured' and control['original_prefix_matches']:
        out['full_batch_control_delta']=delta(full_vec,control_vec)
        out['full_batch_control_argmax_flip']=control['argmax']!=full['argmax']
    return out
