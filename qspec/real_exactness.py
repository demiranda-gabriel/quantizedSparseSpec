"""Predeclared per-emitted-token probability gate; near ties never waive its bounds."""
from __future__ import annotations
import numpy as np
import torch

POLICY=dict(version=1,total_variation=.02,max_probability_error=.01,near_tie_probability_gap=.01,
    dtype='bfloat16',attention='sdpa',reference='Pinned original dense BF16 HF model, teacher-forced on each actual emitted prefix',
    rule='Every output token including EOS and filler tails must pass both bounds. Argmax tie classifications are diagnostic only; no mismatch or coverage exemptions.')


def validate_trace(trace,tokens,vocab):
    ptr=trace['indptr'];ids=trace['indices'];p=trace['probabilities']
    if ptr.dtype.kind!='i' or ids.dtype.kind!='i' or p.dtype!=np.float32:raise ValueError('Invalid support trace dtypes')
    if ptr.shape!=(len(tokens)+1,) or ptr[0]!=0 or ptr[-1]!=len(ids) or p.shape!=ids.shape or np.any(np.diff(ptr)<=0):raise ValueError('Missing/empty target support row')
    if np.any(ids<0) or np.any(ids>=vocab) or not np.isfinite(p).all() or np.any(p<=0):raise ValueError('Invalid support entry')
    for j,token in enumerate(tokens):
        idx=ids[ptr[j]:ptr[j+1]];val=p[ptr[j]:ptr[j+1]]
        if np.any(np.diff(idx)<=0) or not np.isclose(val.sum(),1.,atol=1e-5):raise ValueError('Unsorted/unnormalized target support')
        if token not in idx:raise ValueError('Emitted token has zero native target probability')


def compare_rows(trace,start,reference,emitted):
    """Exact full-vocabulary TV/max error from lossless native CSR supports."""
    n,v=reference.shape;ptr=trace['indptr'][start:start+n+1];base=int(ptr[0]);counts=np.diff(ptr)
    ids=trace['indices'][base:int(ptr[-1])];values=trace['probabilities'][base:int(ptr[-1])]
    if len(ptr)!=n+1 or len(emitted)!=n or not torch.isfinite(reference).all():raise ValueError('Invalid reference row coverage')
    if (reference<0).any() or ((reference.sum(-1)-1).abs()>1e-5).any():raise ValueError('Invalid reference probabilities')
    native=torch.zeros_like(reference)
    row_ids=torch.as_tensor(np.repeat(np.arange(n,dtype=np.int64),counts),device=reference.device)
    native[row_ids,torch.as_tensor(ids.astype(np.int64),device=reference.device)]=torch.as_tensor(values,device=reference.device)
    delta=(native-reference).abs();tv=delta.sum(-1)*.5;maximum=delta.amax(-1)
    natmax,natid=native.max(-1);refmax,refid=reference.max(-1)
    rows=torch.arange(n,device=reference.device)
    top1_diff=natid!=refid
    near=top1_diff&((natmax-native[rows,refid])<=POLICY['near_tie_probability_gap'])&((refmax-reference[rows,natid])<=POLICY['near_tie_probability_gap'])
    passed=(tv<=POLICY['total_variation'])&(maximum<=POLICY['max_probability_error'])
    tokens=torch.as_tensor(emitted,device=reference.device,dtype=torch.long)
    if not ((tokens>=0)&(tokens<v)).all():raise ValueError('Invalid emitted token')
    return dict(total_variation=tv.detach().cpu().numpy(),max_probability_error=maximum.detach().cpu().numpy(),
        passed=passed.detach().cpu().numpy(),top1_disagrees=top1_diff.detach().cpu().numpy(),near_tie=near.detach().cpu().numpy(),
        native_emitted_probability=native[rows,tokens].detach().cpu().numpy(),reference_emitted_probability=reference[rows,tokens].detach().cpu().numpy())


def summarize_observation(metrics,expected):
    if sum(len(m['passed']) for m in metrics)!=expected or expected<1:raise ValueError('Incomplete teacher-forced output coverage')
    joined={key:np.concatenate([m[key] for m in metrics]) for key in metrics[0]}
    bad=np.flatnonzero(~joined['passed'])
    return dict(status='PASS' if not len(bad) else 'FAIL',checked_tokens=expected,failed_tokens=int(len(bad)),
        max_total_variation=float(joined['total_variation'].max()),max_probability_error=float(joined['max_probability_error'].max()),
        mean_total_variation=float(joined['total_variation'].mean()),top1_disagreements=int(joined['top1_disagrees'].sum()),
        near_tie_disagreements=int(joined['near_tie'].sum()),first_bad_token_indices=bad[:32].tolist(),
        first_bad_metrics=[dict(output_index=int(i),total_variation=float(joined['total_variation'][i]),
            max_probability_error=float(joined['max_probability_error'][i]),near_tie=bool(joined['near_tie'][i])) for i in bad[:32]])
