"""Real-prompt native sampler adapter; no native imports at module import time."""
from __future__ import annotations
import torch
from .real_sampling import sample_uniform,verify_batched,_require
from .real_trace import ProbabilitySnapshot
from .spec import warp_probs


class NativeRealSampler:
    def __init__(self,engine):self.engine=engine;self.scheduler=None;self.metadata=None;self.last_role=None;self.sentinel_rounds=0

    def prepare(self,scheduler,metadata,selected):
        self.scheduler=scheduler;self.metadata=metadata;self.last_role=selected

    def __call__(self,logits,sampling_metadata,clip_length):
        scheduler=self.scheduler;active=scheduler.active_requests
        roles={r.status.name for r in active}
        if len(roles)!=1 or roles=={'STALL'}:raise RuntimeError('Real sampler requires one live role')
        role=next(iter(roles));probs=warp_probs(logits[:clip_length],**self.engine.warp)
        ids=torch.zeros((clip_length,),device=probs.device,dtype=torch.int64)
        ptr=self.metadata['token_indptr'];rows=[];requests=[];uniforms=[]
        if role=='DRAFT':
            if len(active)!=self.engine.batch or clip_length!=len(active):raise RuntimeError('Draft GEMM bank requires a full batch')
            for i,r in enumerate(active):
                rows.append(i);requests.append(r);uniforms.append(r.real_rng.draw('proposal',1))
        else:
            for i,r in enumerate(active):
                if role=='VERIFY' or r.len_kv_cache==r.len_token_ids:
                    rows.append(ptr[i+1]-1);requests.append(r);uniforms.append(r.real_rng.draw('target',1))
        if rows:
            rowids=torch.tensor(rows,device=probs.device,dtype=torch.long)
            u=torch.cat(uniforms).to(probs.device,non_blocking=True)
            drawn=sample_uniform(probs[rowids],u)
            ids[rowids]=drawn
        if role=='DRAFT':
            if self.engine.arm in ('w4_sparse','w4_full') and self.last_role is not self.engine.model.draft:raise RuntimeError('W4 proposals used a target wrapper')
            for i,r in enumerate(active):
                r.real_q.append(probs[i].detach().clone());r.real_proposals.append(ids[i].detach().clone())
                r.real_q_roles.append(self.last_role is self.engine.model.draft)
        elif role=='VERIFY':
            if self.last_role is not self.engine.model.target:raise RuntimeError('Verification used draft weights')
            snap=ProbabilitySnapshot(probs)
            for i,r in enumerate(active):r.real_verify=(snap,ptr[i],ptr[i+1])
        else:
            if self.last_role is not self.engine.model.target:raise RuntimeError('Prefill/full decode used draft weights')
            if rows:
                snap=ProbabilitySnapshot(probs[rowids])
                for i,r in enumerate(requests):
                    output_index=r.len_token_ids-r.len_input
                    r.real_targets[output_index]=(snap,i)
        return ids,probs

    def reject(self,*,draft_token_ids,num_draft_tokens,cu_num_draft_tokens,max_spec_len,draft_probs,target_probs,bonus_token_ids):
        requests=[r for r in self.scheduler.active_requests if r.status.name==('STALL' if self.scheduler.async_on else 'VERIFY')]
        b=len(requests);k=self.engine.k;v=draft_probs.shape[-1]
        if b!=self.engine.batch or any(int(n)!=k for n in num_draft_tokens):raise RuntimeError('Nonaligned real rejection batch')
        proposals=draft_token_ids.reshape(b,k);q=draft_probs.reshape(b,k,v);p=target_probs.reshape(b,k,v)
        expected_q=torch.stack([torch.stack(r.real_q) for r in requests])
        expected_ids=torch.stack([torch.stack(r.real_proposals) for r in requests]).to(proposals.dtype)
        # This compares independent pre-scatter snapshots to the actual gathered rejection inputs.
        _require((q==expected_q).all(),'Actual rejection q differs from generated warped draft q')
        _require((proposals==expected_ids).all(),'Actual rejection proposals differ from sampled draft tokens')
        if self.engine.arm in ('w4_sparse','w4_full') and not all(all(r.real_q_roles) for r in requests):raise RuntimeError('Missing W4 role sentinel')
        accept=torch.stack([r.real_rng.draw('accept',k) for r in requests]).to(q.device,non_blocking=True)
        correction=torch.cat([r.real_rng.draw('correction',1) for r in requests]).to(q.device,non_blocking=True)
        result=verify_batched(proposals,q,p,accept,correction,bonus_tokens=bonus_token_ids)
        first=result.first_reject.cpu().tolist()
        for r,rejection in zip(requests,first):r.real_first_reject=int(rejection)
        self.sentinel_rounds+=b
        padded=torch.full((b,max_spec_len+1),-1,dtype=torch.int32,device=q.device)
        padded[:,:k+1]=result.outputs
        return padded
