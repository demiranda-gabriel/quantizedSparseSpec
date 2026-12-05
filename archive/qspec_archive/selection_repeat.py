"""CPU validation separates top-k membership correctness from winner ordering."""
import hashlib
import numpy as np


def row_scores(kind,n):
    values=np.arange(n,dtype=np.float32)
    if kind=='cutoff_ties':values=np.floor(values/8)
    elif kind=='all_equal':values.fill(0)
    elif kind not in ('distinct','copy_all'):raise ValueError('Unknown immutable score case')
    return values.astype(np.float16)


def evidence(payload,scores,starts,ks,*,poison=-777):
    ordered=[];sets=[]
    if payload.ndim!=4 or payload.shape[0]!=len(scores):raise ValueError('Wrong topk payload geometry')
    for i,(values,start,k) in enumerate(zip(scores,starts,ks)):
        selected=payload[i,...,:k];tail=payload[i,...,k:]
        if not np.all(tail==poison):raise ValueError('Topk wrote beyond k')
        position=selected-start
        if not np.all((position>=0)&(position<len(values))):raise ValueError('Topk selected invalid physical page')
        sorted_ids=np.sort(selected,axis=-1)
        if k>1 and not np.all(np.diff(sorted_ids,axis=-1)>0):raise ValueError('Topk selected duplicate page')
        if k:
            threshold=np.sort(values)[-k];selected_values=values[position]
            if not np.all(selected_values>=threshold):raise ValueError('Topk selected below kth score')
            if not np.all((selected_values>threshold).sum(-1)==int((values>threshold).sum())):
                raise ValueError('Topk omitted a strict winner in favor of a cutoff tie')
        ordered.append(selected.astype('<i4').tobytes());sets.append(sorted_ids.astype('<i4').tobytes())
    return dict(ordered_sha256=hashlib.sha256(b''.join(ordered)).hexdigest(),set_sha256=hashlib.sha256(b''.join(sets)).hexdigest(),
        membership_valid=True,unique_valid_pages=True,tails_unchanged=True)
