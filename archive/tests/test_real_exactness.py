"""Lossless full-vocabulary probability gate, ties, and no missing output-prefix exemptions."""
import numpy as np
import pytest
import torch
from qspec_archive.real_exactness import compare_rows,summarize_observation,validate_trace


def trace():
    return dict(indptr=np.array([0,2,4],np.int64),indices=np.array([0,2,0,1],np.int32),
        probabilities=np.array([.4,.6,.501,.499],np.float32))


def test_identical_rows_and_near_tie_top1_flip_pass_probability_bounds():
    t=trace();validate_trace(t,[2,0],3)
    m=compare_rows(t,0,torch.tensor([[.4,0.,.6],[.499,.501,0.]]),[2,0]);r=summarize_observation([m],2)
    assert r['status']=='PASS' and r['checked_tokens']==2 and r['near_tie_disagreements']==1 and r['top1_disagreements']==1
    assert np.allclose(m['total_variation'],[0.,.002],atol=1e-6)


def test_small_top1_flip_never_exempts_large_off_top1_distribution_error():
    t=trace();t['probabilities']=np.array([.4,.6,.501,.499],np.float32)
    m=compare_rows(t,0,torch.tensor([[.42,0.,.58],[.481,.49,.029]]),[2,0]);r=summarize_observation([m],2)
    assert r['status']=='FAIL' and r['failed_tokens']==2 and r['first_bad_token_indices']==[0,1]
    assert m['near_tie'][1] and not m['passed'][1]


def test_tv_counts_missing_native_support_mass_and_compares_chunks():
    t=trace()
    first=compare_rows(t,0,torch.tensor([[.39,.02,.59]]),[2])
    second=compare_rows(t,1,torch.tensor([[.501,.499,0.]]),[0])
    assert np.isclose(first['total_variation'][0],.02,atol=1e-6)
    assert summarize_observation([first,second],2)['checked_tokens']==2
    with pytest.raises(ValueError,match='coverage'):summarize_observation([first],2)


@pytest.mark.parametrize('change',['row_count','empty','unsorted','duplicates','nonfinite','zero_emitted','unnormalized','bad_id'])
def test_malformed_or_missing_target_support_fails_closed(change):
    t=trace();tokens=[2,0]
    if change=='row_count':t['indptr']=np.array([0,4],np.int64)
    elif change=='empty':t['indptr']=np.array([0,0,4],np.int64)
    elif change=='unsorted':t['indices'][:2]=[2,0]
    elif change=='duplicates':t['indices'][:2]=[2,2]
    elif change=='nonfinite':t['probabilities'][0]=float('nan')
    elif change=='zero_emitted':tokens=[1,0]
    elif change=='unnormalized':t['probabilities'][0]=.3
    else:t['indices'][0]=99
    with pytest.raises(ValueError):validate_trace(t,tokens,3)
