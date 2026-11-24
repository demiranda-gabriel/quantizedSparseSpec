"""Lossless sparse target-probability traces and real-workload accounting."""
from __future__ import annotations
from collections import Counter
import numpy as np
import torch


class ProbabilitySnapshot:
    """Snapshot before graph buffer reuse; retain every nonzero warped probability.

    The common top-k20 case copies a fixed64-wide buffer. Large cutoff ties fall
    back to the complete row, rather than silently truncating the support.
    Materialize only when the matching generated tokens are consumed on the host.
    """
    def __init__(self,probs,width=64):
        self.full=probs.detach().clone()
        width=min(width,probs.shape[-1])
        self.values,self.indices=self.full.topk(width,dim=-1)
        self.counts=(self.full>0).sum(-1)
        self.cached=None

    def materialize(self):
        if self.cached is not None:return self.cached
        counts=self.counts.cpu().tolist();values=self.values.cpu().numpy();indices=self.indices.cpu().numpy()
        rows=[]
        for i,n in enumerate(counts):
            if n>values.shape[-1]:
                full=self.full[i].cpu().numpy();idx=np.flatnonzero(full>0);val=full[idx]
            else:
                idx=indices[i,:n];val=values[i,:n]
            order=np.argsort(idx);idx=idx[order].astype(np.int32);val=val[order].astype(np.float32)
            if not n or not np.isfinite(val).all() or not np.isclose(val.sum(),1.,atol=1e-5):raise ValueError('Invalid target support snapshot')
            rows.append((idx,val))
        self.cached=rows;self.full=None;self.values=None;self.indices=None;self.counts=None
        return rows


def save_trace(path,rows):
    """CSR supports, exactly one row per committed output token, including EOS."""
    counts=[len(idx) for idx,_ in rows];indptr=np.concatenate(([0],np.cumsum(counts,dtype=np.int64)))
    indices=np.concatenate([idx for idx,_ in rows]) if rows else np.empty(0,dtype=np.int32)
    values=np.concatenate([val for _,val in rows]) if rows else np.empty(0,dtype=np.float32)
    np.savez_compressed(path,indptr=indptr,indices=indices,probabilities=values)


def summarize_real(completed,tails,rounds,iterations,elapsed,batch,expected):
    if elapsed<=0:raise ValueError('Positive elapsed time required')
    scored=[r for r in completed if r['entry']['scored']]
    ids=[r['entry']['observation_id'] for r in scored]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate scored completion')
    if len(ids)!=expected:raise ValueError('Incomplete scored cohort; partial runs cannot publish throughput/accuracy')
    counts=Counter();contexts=[]
    for row in iterations:
        counts[(row['phase'],row['batch'])]+=1
        contexts.extend(row['contexts'])
        if row['phase']!='prefill' and row['batch']!=batch:raise ValueError('Decoding lost full batch')
    all_tokens=sum(len(r['output_ids']) for r in completed+tails)
    scored_tokens=sum(len(r['output_ids']) for r in scored)
    appended=sum(r['appended'] for r in rounds)
    emitted_contexts=np.concatenate([np.arange(len(r['output_ids']),dtype=np.int32)+len(r['entry']['prompt_token_ids'])
        for r in completed+tails if r['output_ids']])
    def distribution(values):
        return dict(min=int(np.min(values)),max=int(np.max(values)),p10=float(np.quantile(values,.1)),
            median=float(np.median(values)),p90=float(np.quantile(values,.9))) if len(values) else None
    return dict(status='measured',seconds=elapsed,output_tokens=all_tokens,scored_output_tokens=scored_tokens,
        output_tokens_per_second=all_tokens/elapsed,scored_output_tokens_per_second=scored_tokens/elapsed,
        completed_scored=len(scored),completed_fillers=len(completed)-len(scored),censored_fillers=len(tails),
        filler_tokens=all_tokens-scored_tokens,E_R=appended/len(rounds) if rounds else None,
        proposal_acceptance=sum(r['accepted'] for r in rounds)/sum(r['proposed'] for r in rounds) if rounds else None,
        round_count=len(rounds),context=distribution(emitted_contexts),iteration_context=distribution(contexts),
        context_policy='context is prefix length per committed output token; iteration_context is request length sampled per engine iteration',
        occupied_batch=[dict(phase=phase,batch=b,iterations=n) for (phase,b),n in sorted(counts.items())],
        timing_policy='Model load/capture/preflight excluded; all prompt prefill, refill, sampling, rejection, support tracing and draining included; grading/artifact compression excluded',
        throughput_policy='All committed outputs including EOS and censored filler prefixes; scored goodput reported separately')
