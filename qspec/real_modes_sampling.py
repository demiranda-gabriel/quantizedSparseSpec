"""Separate-v2 real-prompt sampler modes; no native imports at module import time."""
from __future__ import annotations
import torch
from .real_sampling import sample_uniform,verify_batched,_require,_probabilities
from types import FunctionType
from .real_trace import ProbabilitySnapshot
from .spec import warp_probs

# Arms whose DRAFT proposals must come from the packed W4 draft wrapper.
W4_DRAFT_ARMS=('w4_sparse','w4_full')


class OmittedSnapshot:
    """Keep row geometry/bookkeeping without cloning, topk or D2H supports."""
    def __init__(self,probs):self.rows=probs.shape[0]
    def materialize(self):return [None]*self.rows


class _Snapshot:
    def __init__(self,probs,prof):
        self.prof=prof;self.snapshot=prof.call('support_snapshot',ProbabilitySnapshot,probs,gpu=True)
    def materialize(self):return self.prof.call('support_materialize',self.snapshot.materialize)


class ModeSampler:
    def __init__(self,engine):
        self.engine=engine;self.scheduler=None;self.metadata=None;self.last_role=None;self.sentinel_rounds=0
        self.prof=engine.prof;self.timing_only=engine.timing_only
        # Private function globals instrument the unchanged probability math, without
        # replacing functions used by the original producer or any other engine.
        def check(p):return self.prof.call('probability_checks',_probabilities,p,gpu=True)
        self.sample=FunctionType(sample_uniform.__code__,dict(sample_uniform.__globals__,_probabilities=check),
            sample_uniform.__name__,sample_uniform.__defaults__,sample_uniform.__closure__)
        self.sample.__kwdefaults__=sample_uniform.__kwdefaults__
        self.verify=FunctionType(verify_batched.__code__,dict(verify_batched.__globals__,
            _probabilities=check,sample_uniform=self._sample),verify_batched.__name__,verify_batched.__defaults__,verify_batched.__closure__)
        self.verify.__kwdefaults__=verify_batched.__kwdefaults__

    def _sample(self,probs,uniforms,*,validate=None):
        if validate is None:validate=not self.timing_only
        return self.prof.call('categorical_cdf',self.sample,probs,uniforms,validate=validate,gpu=True)

    def _snapshot(self,probs):
        return OmittedSnapshot(probs) if self.timing_only else _Snapshot(probs,self.prof)

    def _draw(self,r,label,count):return self.prof.call('cpu_rng',r.real_rng.draw,label,count)

    def _uniform_transfer(self,uniforms,device,*,stack=False):
        def transfer():
            return (torch.stack(uniforms) if stack else torch.cat(uniforms)).to(device,non_blocking=True)
        return self.prof.call('rng_pack_h2d',transfer,gpu=True)

    def prepare(self,scheduler,metadata,selected):
        self.scheduler=scheduler;self.metadata=metadata;self.last_role=selected

    def __call__(self,logits,sampling_metadata,clip_length):
        scheduler=self.scheduler;active=scheduler.active_requests
        roles={r.status.name for r in active}
        if len(roles)!=1 or roles=={'STALL'}:raise RuntimeError('Real sampler requires one live role')
        role=next(iter(roles));probs=self.prof.call('sampling_warp',warp_probs,logits[:clip_length],gpu=True,**self.engine.warp)
        ids=torch.zeros((clip_length,),device=probs.device,dtype=torch.int64)
        ptr=self.metadata['token_indptr'];rows=[];requests=[];uniforms=[]
        if role=='DRAFT':
            if len(active)!=self.engine.batch or clip_length!=len(active):raise RuntimeError('Draft GEMM bank requires a full batch')
            for i,r in enumerate(active):
                rows.append(i);requests.append(r);uniforms.append(self._draw(r,'proposal',1))
        else:
            for i,r in enumerate(active):
                if role=='VERIFY' or r.len_kv_cache==r.len_token_ids:
                    rows.append(ptr[i+1]-1);requests.append(r);uniforms.append(self._draw(r,'target',1))
        if rows:
            rowids=torch.tensor(rows,device=probs.device,dtype=torch.long)
            u=self._uniform_transfer(uniforms,probs.device)
            drawn=self._sample(probs[rowids],u)
            ids[rowids]=drawn
        if role=='DRAFT':
            if self.engine.arm in W4_DRAFT_ARMS and self.last_role is not self.engine.model.draft:raise RuntimeError('W4 proposals used a target wrapper')
            if not self.timing_only:
                with self.prof.scope('q_sentinel_snapshot',gpu=True):
                    for i,r in enumerate(active):
                        r.real_q.append(probs[i].detach().clone());r.real_proposals.append(ids[i].detach().clone())
                        r.real_q_roles.append(self.last_role is self.engine.model.draft)
        elif role=='VERIFY':
            if self.last_role is not self.engine.model.target:raise RuntimeError('Verification used draft weights')
            snap=self._snapshot(probs)
            for i,r in enumerate(active):r.real_verify=(snap,ptr[i],ptr[i+1])
        else:
            if self.last_role is not self.engine.model.target:raise RuntimeError('Prefill/full decode used draft weights')
            if rows:
                snap=self._snapshot(probs[rowids])
                for i,r in enumerate(requests):
                    output_index=r.len_token_ids-r.len_input
                    r.real_targets[output_index]=(snap,i)
        return ids,probs

    def reject(self,*,draft_token_ids,num_draft_tokens,cu_num_draft_tokens,max_spec_len,draft_probs,target_probs,bonus_token_ids):
        requests=[r for r in self.scheduler.active_requests if r.status.name==('STALL' if self.scheduler.async_on else 'VERIFY')]
        b=len(requests);k=self.engine.k;v=draft_probs.shape[-1]
        if b!=self.engine.batch or any(int(n)!=k for n in num_draft_tokens):raise RuntimeError('Nonaligned real rejection batch')
        proposals=draft_token_ids.reshape(b,k);q=draft_probs.reshape(b,k,v);p=target_probs.reshape(b,k,v)
        if not self.timing_only:
            with self.prof.scope('q_sentinel_check',gpu=True):
                expected_q=torch.stack([torch.stack(r.real_q) for r in requests])
                expected_ids=torch.stack([torch.stack(r.real_proposals) for r in requests]).to(proposals.dtype)
                # This compares independent pre-scatter snapshots to the actual gathered rejection inputs.
                _require((q==expected_q).all(),'Actual rejection q differs from generated warped draft q')
                _require((proposals==expected_ids).all(),'Actual rejection proposals differ from sampled draft tokens')
                if self.engine.arm in W4_DRAFT_ARMS and not all(all(r.real_q_roles) for r in requests):raise RuntimeError('Missing W4 role sentinel')
        accept=self._uniform_transfer([self._draw(r,'accept',k) for r in requests],q.device,stack=True)
        correction=self._uniform_transfer([self._draw(r,'correction',1) for r in requests],q.device)
        result=self.prof.call('rejection_math',self.verify,proposals,q,p,accept,correction,bonus_tokens=bonus_token_ids,validate=not self.timing_only,gpu=True)
        first=self.prof.call('first_reject_d2h',lambda:result.first_reject.cpu().tolist())
        for r,rejection in zip(requests,first):r.real_first_reject=int(rejection)
        if not self.timing_only:self.sentinel_rounds+=b
        padded=torch.full((b,max_spec_len+1),-1,dtype=torch.int32,device=q.device)
        padded[:,:k+1]=result.outputs
        return padded
