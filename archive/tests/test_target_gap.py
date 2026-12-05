"""Raw-logit/warp amplification diagnostics and native output-row geometry."""
import numpy as np
import pytest
from qspec_archive.target_gap import generated_row,softmax,distance,raw_comparison,cutoff_info


def test_native_sampling_row_maps_bootstrap_decode_and_async_lookahead():
    ptr=[0,4,11]
    assert generated_row(ptr,0,40,40,True)==(3,0)
    assert generated_row(ptr,1,46,40,True)==(10,6)
    assert generated_row(ptr,1,40,40,False) is None


def test_nucleus_boundary_can_amplify_tiny_raw_probability_change():
    p=np.array([.7,.25,.05]);q=np.array([.6999,.25,.0501])
    rawp=np.log(p)*.6;rawq=np.log(q)*.6
    pp=np.array([.7/.95,.25/.95,0.]);pq=q
    r=raw_comparison(rawp,rawq,pp,pq,top_k=3)
    assert r['temperature_only']['total_variation']<.001 and r['project_warp']['total_variation']>.04
    assert np.allclose(softmax(rawp,.6),p)


def test_large_forward_difference_is_visible_before_truncation():
    a=np.array([0.,0.,0.]);b=np.array([3.,0.,0.]);pa=softmax(a,.6);pb=softmax(b,.6)
    r=raw_comparison(a,b,pa,pb,top_k=3)
    assert r['temperature_only']['total_variation']>.6 and r['raw_logits']['max_abs']==3.


def test_logit_constant_shift_is_reported_but_softmax_invariant():
    a=np.array([1000.,1001.,999.]);b=a+13.;p=softmax(a,.6)
    r=raw_comparison(a,b,p,p,top_k=3)
    assert r['raw_logits']['max_abs']==13 and r['raw_logits']['centered_rms']==0
    assert r['temperature_only']['total_variation']<1e-12


def test_topk_preserves_all_cutoff_ties_and_reports_boundaries():
    raw=np.array([0.,0.,-1.]);p=softmax(raw,1.,1)
    assert np.allclose(p,[.5,.5,0.])
    info=cutoff_info(raw,p,temperature=1.,top_k=1)
    assert info['topk_cutoff_gap']==0 and info['project_support']==[0,1]


def test_bad_raw_vectors_are_not_summarized_as_numeric_agreement():
    with pytest.raises(ValueError):softmax(np.array([0.,float('nan')]))
    with pytest.raises(ValueError):distance(np.array([1.,0.]),np.array([1.]))
