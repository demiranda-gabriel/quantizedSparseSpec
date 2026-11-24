"""Exact batched law, zero-mass boundaries, EOS/cap metadata and per-request RNG isolation."""
import array
import pytest
import torch
from qspec.real_sampling import RequestRNG,commit_round,sample_uniform,verify_batched


def test_categorical_skips_zero_mass_at_uniform_zero_and_near_one():
    p=torch.tensor([[0.,.25,.75,0.],[0.,0.,1.,0.]])
    assert sample_uniform(p,torch.tensor([0.,.999999999],dtype=torch.float64)).tolist()==[1,2]
    assert sample_uniform(p,torch.tensor([.25,0.],dtype=torch.float64)).tolist()==[2,2]


@pytest.mark.parametrize('p,u',[(torch.tensor([[0.,0.]]),torch.tensor([.5])),
    (torch.tensor([[1.,-1.]]),torch.tensor([.5])),(torch.tensor([[1.,0.]]),torch.tensor([1.])),
    (torch.tensor([[float('nan'),0.]]),torch.tensor([.5]))])
def test_bad_probabilities_and_uniforms_reject(p,u):
    with pytest.raises(ValueError):sample_uniform(p,u)


def test_first_rejection_and_all_accepted_bonus_have_exact_layout():
    q=torch.tensor([[[.5,.5],[.5,.5]],[[.5,.5],[.5,.5]],[[.5,.5],[.5,.5]]])
    p=torch.tensor([[[.25,.75],[.5,.5],[.5,.5]],[[.5,.5],[.25,.75],[.5,.5]],[[.5,.5],[.5,.5],[.5,.5]]])
    proposals=torch.zeros((3,2),dtype=torch.int32)
    r=verify_batched(proposals,q,p,torch.tensor([[.5,.1],[.1,.5],[.1,.1]]),torch.tensor([.3,.3,.3]),bonus_uniforms=torch.tensor([.1,.1,.9]))
    assert r.first_reject.tolist()==[0,1,2] and r.outputs.tolist()==[[1,-1,-1],[0,1,-1],[0,0,1]]
    # Equivalent native interface: first-k target distributions plus independently sampled bonus IDs.
    native=verify_batched(proposals,q,p[:,:2],torch.tensor([[.5,.1],[.1,.5],[.1,.1]]),torch.tensor([.3,.3,.3]),bonus_tokens=torch.tensor([0,0,1]))
    assert torch.equal(native.outputs,r.outputs)


def test_zero_probability_proposal_is_a_hard_failure():
    q=torch.tensor([[[0.,1.]]]);p=torch.tensor([[[.5,.5],[.5,.5]]])
    with pytest.raises(ValueError,match='zero probability'):
        verify_batched(torch.tensor([[0]]),q,p,torch.tensor([[.2]]),torch.tensor([.2]),bonus_uniforms=torch.tensor([.2]))


@pytest.mark.parametrize('proposals,outputs,reject,remaining,expected,reason,accepted,correction,bonus',[
    ([7,2],[7,2,3],2,10,[7],'eos',1,False,False),
    ([7,2],[3,-1,-1],0,10,[3],'none',0,True,False),
    ([2,3],[2,3,7],2,10,[2,3,7],'eos',2,False,True),
    ([2,3],[2,7,-1],1,10,[2,7],'eos',1,True,False),
    ([2,3],[2,3,4],2,1,[2],'cap',1,False,False),
    ([2,7],[2,7,4],2,2,[2,7],'eos',2,False,False),
])
def test_terminal_accounting_handles_accepted_rejected_and_bonus_eos(proposals,outputs,reject,remaining,expected,reason,accepted,correction,bonus):
    result=commit_round(array.array('i',proposals),outputs,reject,eos_ids=[7],remaining=remaining)
    assert result.appended==expected and result.terminal_reason==reason and result.n_accepted==accepted
    assert result.appended_correction==correction and result.appended_bonus==bonus


def test_invalid_padding_and_accepted_prefix_reject():
    with pytest.raises(ValueError):commit_round([1,2],[1,-1,3],1,eos_ids=[],remaining=10)
    with pytest.raises(ValueError):commit_round([1,2],[0,3,-1],1,eos_ids=[],remaining=10)


def test_request_rng_isolated_and_resumes_under_non_cpu_default_device():
    rng=RequestRNG(123);other=RequestRNG(999)
    first=rng.draw('proposal',5);other.draw('proposal',100);saved=rng.state();expected=rng.draw('proposal',10)
    with torch.device('meta'):
        restored=RequestRNG.restore(saved);actual=restored.draw('proposal',10)
    assert actual.device.type=='cpu' and torch.equal(actual,expected)
    assert torch.equal(first,RequestRNG(123).draw('proposal',5))
    assert not torch.equal(first,RequestRNG(123).draw('target',5))


def test_two_token_stream_joint_law_matches_target_not_draft():
    # Collect two emitted tokens per sequence, spanning rounds after first-position rejection.
    # This avoids conditioning on round length, which would bias the accepted-prefix distribution.
    n=30000;k=2;gen=torch.Generator().manual_seed(873)
    target=torch.tensor([.2,.2,.6]);draft=torch.tensor([.6,.3,.1])
    q=draft.expand(n,k,3);p=target.expand(n,k+1,3)
    collected=torch.full((n,2),-1,dtype=torch.long);counts=torch.zeros(n,dtype=torch.long)
    for _ in range(2):
        props=sample_uniform(draft.expand(n*k,3),torch.rand(n*k,generator=gen,dtype=torch.float64)).reshape(n,k)
        result=verify_batched(props,q,p,torch.rand((n,k),generator=gen,dtype=torch.float64),
            torch.rand(n,generator=gen,dtype=torch.float64),bonus_uniforms=torch.rand(n,generator=gen,dtype=torch.float64))
        for column in range(k+1):
            use=(result.outputs[:,column]>=0)&(counts<2);rows=use.nonzero().squeeze(-1)
            collected[rows,counts[rows]]=result.outputs[rows,column];counts[rows]+=1
    assert (counts==2).all()
    observed=torch.bincount(collected[:,0]*3+collected[:,1],minlength=9).double()/n
    expected=(target[:,None]*target[None,:]).reshape(-1).double()
    assert (observed-expected).abs().max()<.015
