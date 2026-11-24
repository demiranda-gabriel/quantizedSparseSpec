"""Raw target-gap diagnostics. No operational gate thresholds are changed here."""
from __future__ import annotations
import numpy as np


def generated_row(token_indptr,request_index,token_count,input_count,fully_prefilled):
    """NORMAL sampling row and zero-based next-output index, including async lookahead."""
    if not fully_prefilled:return None
    return int(token_indptr[request_index+1])-1,int(token_count-input_count)


def softmax(vector,temperature=1.,top_k=0):
    x=np.asarray(vector,dtype=np.float64)/temperature
    if x.ndim!=1 or not np.isfinite(x).all() or temperature<=0:raise ValueError('Finite raw logit vector required')
    if top_k and top_k<len(x):x=np.where(x>=np.partition(x,-top_k)[-top_k],x,-np.inf)
    x=np.exp(x-x.max());return x/x.sum()


def distance(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);d=np.abs(a-b)
    if a.shape!=b.shape or a.ndim!=1 or not np.isfinite(d).all():raise ValueError('Invalid diagnostic vector comparison')
    return dict(total_variation=float(d.sum()*.5),max_abs=float(d.max()))


def raw_comparison(a,b,pa,pb,temperature=.6,top_k=20):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);delta=a-b
    return dict(raw_logits=dict(max_abs=float(np.abs(delta).max()),rms=float(np.sqrt(np.mean(delta**2))),
        centered_rms=float(np.sqrt(np.mean((delta-delta.mean())**2)))),
        unscaled_softmax=distance(softmax(a),softmax(b)),
        temperature_only=distance(softmax(a,temperature),softmax(b,temperature)),
        top_k_only=distance(softmax(a,temperature,top_k),softmax(b,temperature,top_k)),
        project_warp=distance(pa,pb))


def cutoff_info(raw,project,temperature=.6,top_k=20):
    raw=np.asarray(raw,dtype=np.float64);p=softmax(raw,temperature,top_k);order=np.argsort(-raw,kind='stable')
    positive=np.flatnonzero(p>0);cum=np.cumsum(np.sort(p[positive]));boundary=np.argmin(np.abs(cum-.05))
    return dict(top_ids=order[:8].tolist(),top_logits=raw[order[:8]].tolist(),top2_margin=float(raw[order[0]]-raw[order[1]]),
        topk_cutoff_gap=float(raw[order[top_k-1]]-raw[order[top_k]]) if len(raw)>top_k else None,
        nucleus_cumulative_nearest_drop05=float(cum[boundary]),nucleus_distance_to_drop05=float(abs(cum[boundary]-.05)),
        project_support=np.flatnonzero(project>0).tolist())
