"""Held-prefix Pillar role controls and independent probability-row audits."""
from __future__ import annotations
import numpy as np
import torch
from qspec_archive.prefix_controls import PROBES
from qspec.real_trace import ProbabilitySnapshot

VARIANTS=('normal9','verify9','verify9_repeat','verify9_future')


def groups(records,scenes,vocab_size):
    result=[]
    for run,rows in records.items():
        indexed={r['entry']['observation_id']:r for r in rows}
        for probe in PROBES:
            source=scenes[run][probe];scene=source['prediction_scenes']['4'];current=[]
            if scene['phase']!='verify' or scene['verify_relative_row']!=3 or scene['total_query_rows']!=72:
                raise ValueError('Expected source row4 in a nine-query VERIFY block')
            for row in scene['group']:
                record=indexed[row['id']];prompt=record['entry']['prompt_token_ids'];start=row['n']-1
                suffix=record['output_ids'][start:start+9]
                if start<0 or len(suffix)!=9 or row['query_rows']!=9 or row['kv']!=len(prompt)+start+8:
                    raise ValueError('Cannot reconstruct source query geometry/history')
                current.append(dict(observation_id=row['id'],prompt=prompt,
                    prefix=prompt+record['output_ids'][:start],suffix=suffix,output_before=row['n']))
            probe_index=next(i for i,r in enumerate(current) if r['observation_id']==probe)
            if current[probe_index]['output_before']!=1 or len(current)!=8:
                raise ValueError('Probe must have source row4 at relative query three')
            boot=source['prefill_scenes'];initial=boot[0]
            result.append(dict(key=probe+'_'+run.rsplit('_',1)[-1],probe=probe,source=run,rows=current,
                probe_index=probe_index,prediction_scene=scene,phase=scene['metadata_phase'],
                bootstrap=dict(initial_phase=initial['metadata_phase'],expected_steps=boot,
                    rows=[dict(observation_id=r['id'],prompt=indexed[r['id']]['entry']['prompt_token_ids']) for r in initial['group']]),
                vocab_size=vocab_size,variants=list(VARIANTS),
                scope='Original neighbour order/history lengths/phase. Known committed tokens teacher-force suffixes; original rejected future proposals and draft-written state are not reconstructed.'))
    return result


def suffix_for(row,variant,vocab_size):
    suffix=list(row['suffix'])
    if variant not in VARIANTS:raise ValueError('Unknown Pillar role control')
    if variant=='verify9_future':suffix[4:]=[(x+1)%vocab_size for x in suffix[4:]]
    return suffix


def allocation_order(tails,verify):
    if any(len(p)!=9 for p in tails) or len({p for row in tails for p in row})!=9*len(tails):
        raise ValueError('Need nine unique suffix pages per row')
    return ([p for row in tails for p in row[:8]]+[row[8] for row in tails]) if verify else [p for row in tails for p in row]


def geometry(metadata):
    """Role/score-output metadata deliberately differ; all attention input geometry must match."""
    return {k:list(metadata[k]) for k in ('token_ids','token_indptr','pos_offsets','all_kv_indptr','kv_indptr','kv_len_arr','all_kv_len_arr')}


def audit_rows(probs,ptr,copy_rows,snapshots=None):
    """Compare the real snapshot and native gather to direct indexing and row tags.

    copy_rows is the unchanged FullCachePtr.copy_token_probs GPU operation.
    Independent row tags expose permutations even when probability rows coincide.
    """
    ptr=list(map(int,ptr));n=len(ptr)-1
    if probs.ndim!=2 or ptr!=list(range(0,9*n+1,9)) or probs.shape[0]!=9*n or n!=8:
        raise ValueError('Expected eight contiguous nine-query rows')
    expected=probs.detach().clone()
    if snapshots is None:
        snap=ProbabilitySnapshot(probs);snapshots=[(snap,ptr[i],ptr[i+1]) for i in range(n)]
    if len(snapshots)!=n:raise ValueError('Snapshot request count differs')
    for i,(snap,start,end) in enumerate(snapshots):
        if (start,end)!=(ptr[i],ptr[i+1]):raise ValueError('Snapshot row ownership differs')
        rows=snap.materialize()
        for row in range(start,end):
            # Native run_inference sets the default device to CUDA. These arrays
            # materialize on the host, independently of that ambient default.
            indices,values=rows[row];dense=torch.zeros(probs.shape[1],dtype=torch.float32,device='cpu')
            dense[torch.as_tensor(indices.astype(np.int64),device='cpu')]=torch.as_tensor(values,device='cpu')
            if not torch.equal(dense,expected[row].cpu()):raise ValueError('Snapshot probability row differs')
    starts=np.asarray(ptr[:-1],dtype=np.int32);counts=np.full(n,8,np.int32);dest=np.arange(n,dtype=np.int32)*8
    indices=torch.tensor([p+j for p in ptr[:-1] for j in range(8)],device=probs.device,dtype=torch.long)
    gathered=torch.empty((8*n,probs.shape[1]),dtype=probs.dtype,device=probs.device)
    copy_rows(src_tensor=probs,src_start_pos=starts,tgt_tensor=gathered,tgt_start_pos=dest,token_num_list=counts)
    if not torch.equal(gathered,expected.index_select(0,indices)):raise ValueError('Native gathered target probabilities differ')
    # 1025 columns satisfy the native copy kernel's >1024 stride assertion.
    tags=torch.arange(9*n,device=probs.device,dtype=torch.float32)[:,None].expand(-1,1025).contiguous()
    tags_out=torch.empty((8*n,1025),device=probs.device,dtype=torch.float32)
    copy_rows(src_tensor=tags,src_start_pos=starts,tgt_tensor=tags_out,tgt_start_pos=dest,token_num_list=counts)
    if not torch.equal(tags_out,tags.index_select(0,indices)):raise ValueError('Native gathered row identity differs')
    return dict(status='PASS',snapshot_rows=9*n,gathered_rows=8*n,independent_row_tags=True,
        source_rows=indices.cpu().tolist(),bonus_rows=[p+8 for p in ptr[:-1]]),gathered


def audit_native_update(scheduler,metadata,ids,probs,expected):
    """Stop the ORIGINAL update at its rejection boundary, after actual gathers."""
    class Captured(Exception):pass
    original=scheduler.rejection_sampler;seen={}
    def capture(**kwargs):
        if list(map(int,kwargs['num_draft_tokens']))!=[8]*8:raise ValueError('Actual update draft-count mapping differs')
        if not torch.equal(kwargs['target_probs'],expected):raise ValueError('Actual scheduler gathered a different target row')
        seen.update(status='PASS',actual_scheduler_update=True,target_rows=64,dummy_q_only=True,rejection_executed=False)
        raise Captured()
    scheduler.rejection_sampler=capture
    try:
        try:scheduler.update_requests(metadata['token_indptr'],ids.to(torch.int32),probs,metadata)
        except Captured:
            # The native callback is inside its open "Perform verification" NVTX range.
            torch.cuda.nvtx.range_pop()
        else:raise ValueError('Actual scheduler rejection boundary not reached')
    finally:scheduler.rejection_sampler=original
    return seen
