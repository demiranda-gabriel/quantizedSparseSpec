"""Batched exact speculative rejection using actual warped p/q and explicit random streams.

No model operations or global RNG draws. CUDA assertions stay asynchronous to preserve the
native stream pipeline. Probability arithmetic follows qspec.spec; categorical CDFs use FP64.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
import torch
from .real_workload import trim_commit
from .spec import RoundResult


def _require(condition,message):
    if condition.device.type=='cuda':torch._assert_async(condition,message)
    elif not bool(condition):raise ValueError(message)


def _probabilities(p):
    if p.ndim<2 or p.shape[-1]<1 or p.dtype not in (torch.float32,torch.float64):raise ValueError('Expected floating probability rows')
    _require(torch.isfinite(p).all(),'Nonfinite probabilities')
    _require((p>=0).all(),'Negative probabilities')
    _require(((p.sum(-1)-1).abs()<=1e-5).all(),'Probability rows are not normalized')


def _uniforms(u,shape,device):
    if u.shape!=shape or u.device!=device or not u.is_floating_point():raise ValueError('Uniform geometry/device mismatch')
    _require((torch.isfinite(u)&(u>=0)&(u<1)).all(),'Uniform draws must lie in [0,1)')


def sample_uniform(probs,uniforms,*,validate=True):
    """Categorical draw per row, including zero-probability plateaus and u=0 correctly."""
    if probs.ndim!=2:raise ValueError('Categorical sampling needs [rows,vocab]')
    if validate:_probabilities(probs)
    _uniforms(uniforms,(probs.shape[0],),probs.device)
    cdf=probs.double().cumsum(-1);total=cdf[:,-1]
    _require((total>0).all(),'Cannot sample zero mass')
    threshold=uniforms.double()*total
    # Prevent rounding a valid u<1 to the total, which would select a zero-mass tail.
    threshold=torch.minimum(threshold,torch.nextafter(total,torch.zeros_like(total)))
    result=torch.searchsorted(cdf.contiguous(),threshold.unsqueeze(-1).contiguous(),right=True).squeeze(-1)
    _require((result<probs.shape[1]).all(),'Categorical CDF index overflow')
    return result


@dataclass
class BatchedRound:
    outputs:torch.Tensor
    first_reject:torch.Tensor


def verify_batched(proposals,q,p,accept_uniforms,correction_uniforms,*,bonus_tokens=None,bonus_uniforms=None,validate=True):
    """One fixed-k round for B requests; outputs use -1 padding after correction/bonus.

    q:[B,k,V], p:[B,k+1,V], or [B,k,V] when bonus_tokens are already sampled from
    the warped target bonus distribution. All uniforms are independent of proposals.
    EOS/cap clipping is applied afterward by commit_round, before cache rollback.
    """
    if proposals.ndim!=2 or proposals.dtype not in (torch.int32,torch.int64):raise ValueError('Expected integer [B,k] proposals')
    b,k=proposals.shape
    if k<1 or q.ndim!=3 or p.ndim!=3 or q.shape[:2]!=(b,k) or p.shape[0]!=b or p.shape[-1]!=q.shape[-1]:raise ValueError('Wrong batched p/q geometry')
    if p.shape[1]!=(k+1 if bonus_tokens is None else k):raise ValueError('Wrong target row count for bonus policy')
    if q.device!=proposals.device or p.device!=q.device:raise ValueError('Batched sampler devices differ')
    v=q.shape[-1];device=q.device
    _uniforms(accept_uniforms,(b,k),device);_uniforms(correction_uniforms,(b,),device)
    _require(((proposals>=0)&(proposals<v)).all(),'Proposal token outside vocabulary')
    if validate:_probabilities(q);_probabilities(p)
    if bonus_tokens is None:
        if bonus_uniforms is None:raise ValueError('Bonus uniforms or pre-sampled bonus required')
        bonus_tokens=sample_uniform(p[:,-1],bonus_uniforms,validate=validate)
    elif bonus_tokens.shape!=(b,) or bonus_tokens.device!=device or bonus_tokens.dtype not in (torch.int32,torch.int64):
        raise ValueError('Wrong pre-sampled bonus geometry')
    _require(((bonus_tokens>=0)&(bonus_tokens<v)).all(),'Bonus token outside vocabulary')
    token_index=proposals.long().unsqueeze(-1)
    q_at=q.gather(-1,token_index).squeeze(-1);p_at=p[:,:k].gather(-1,token_index).squeeze(-1)
    _require((q_at>0).all(),'A proposed token has zero probability under its actual q')
    ratio=(p_at.double()/q_at.double()).clamp_max(1.)
    positions=torch.arange(k,device=device,dtype=torch.long).expand(b,k)
    first=torch.where(accept_uniforms.double()>=ratio,positions,k).amin(-1)
    rows=torch.arange(b,device=device,dtype=torch.long);index=first.clamp_max(k-1)
    p_next=p[rows,index];q_next=q[rows,index]
    residual=(p_next-q_next).clamp_min(0);mass=residual.sum(-1,keepdim=True)
    residual=torch.where(mass>0,residual/mass.clamp_min(1e-30),p_next)
    recovered=sample_uniform(residual,correction_uniforms,validate=validate)
    candidate=torch.where(first==k,bonus_tokens.long(),recovered)
    out=torch.full((b,k+1),-1,dtype=proposals.dtype,device=device)
    out[:,:k]=torch.where(positions<first.unsqueeze(-1),proposals,-1)
    out.scatter_(1,first.unsqueeze(-1),candidate.to(proposals.dtype).unsqueeze(-1))
    return BatchedRound(out,first)


def commit_round(proposals,outputs,first_reject,*,eos_ids,remaining):
    """Inclusive EOS/cap truncation with truthful proposal/correction/bonus accounting."""
    proposals=list(proposals);k=len(proposals)
    if type(first_reject) is not int or not 0<=first_reject<=k or not k:raise ValueError('Invalid first rejection')
    valid=[];padding=False
    for token in outputs:
        if token==-1:padding=True
        elif padding:raise ValueError('Nontrailing rejection padding')
        else:valid.append(token)
    if len(valid)!=first_reject+1 or valid[:first_reject]!=proposals[:first_reject]:raise ValueError('Batched output does not match accepted proposal prefix')
    appended,reason=trim_commit(valid,eos_ids=eos_ids,remaining=remaining)
    used_candidate=len(appended)>first_reject
    rejected=used_candidate and first_reject<k
    return RoundResult(appended,k,min(first_reject,len(appended)),rejected,used_candidate and first_reject==k,
        reason,proposals[first_reject] if rejected else None,first_reject if rejected else None)


class RequestRNG:
    """Independent per-observation streams, unaffected by batch mates or model initialization."""
    labels=('target','proposal','accept','correction')
    def __init__(self,seed):
        if type(seed) is not int or seed<0:raise ValueError('Invalid request seed')
        self.seed=seed;self.generators={}
        for label in self.labels:
            value=int(hashlib.sha256(f'{seed}:P2.9:{label}'.encode()).hexdigest()[:15],16)
            self.generators[label]=torch.Generator(device='cpu').manual_seed(value)
    def draw(self,label,count):
        if label not in self.generators or type(count) is not int or count<1:raise ValueError('Invalid RNG stream/count')
        return torch.rand((count,),dtype=torch.float64,device='cpu',generator=self.generators[label])
    def state(self):return dict(seed=self.seed,streams={name:g.get_state().tolist() for name,g in self.generators.items()})
    @classmethod
    def restore(cls,state):
        if set(state['streams'])!=set(cls.labels):raise ValueError('Incomplete RNG checkpoint')
        result=cls(state['seed'])
        for name,values in state['streams'].items():
            if any(type(v) is not int or not 0<=v<=255 for v in values):raise ValueError('Invalid RNG state bytes')
            result.generators[name].set_state(torch.tensor(values,dtype=torch.uint8,device='cpu'))
        return result
