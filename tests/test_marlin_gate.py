"""CPU checks for checkpoint encoding, fusion contracts and a priori gate decisions."""
import copy
import numpy as np
import pytest

from qspec.marlin_gate import (FUSIONS,TOLERANCES,inverse_scales,marlin_permutation,pack_ct,passes,
                               scale_permutation,shapes,unpack_ct,unpack_marlin,validate_config,validate_headers)


def config():
    return dict(hidden_size=2048,head_dim=128,num_attention_heads=16,num_key_value_heads=8,intermediate_size=6144,
                num_hidden_layers=1,attention_bias=False,quantization_config=dict(quant_method='compressed-tensors',format='pack-quantized',
                    config_groups={'g':dict(input_activations=None,output_activations=None,weights=dict(num_bits=4,group_size=128,
                        symmetric=True,strategy='group',type='int',actorder='static'))}))


def test_known_signed_nibbles_and_sign_bit():
    codes=np.array([[-8,-7,-6,-5,-4,-3,-2,-1],[0,1,2,3,4,5,6,7],[7]*8],dtype=np.int8)
    expected=np.array([0x76543210,0xFEDCBA98,0xFFFFFFFF],dtype=np.uint32).view(np.int32).reshape(3,1)
    assert np.array_equal(pack_ct(codes),expected)
    assert np.array_equal(unpack_ct(expected,8),codes)


def test_fused_ct_rows_preserve_q_k_v_boundary_codes():
    q=np.full((64,128),-8,dtype=np.int8);k=np.full((64,128),-1,dtype=np.int8);v=np.full((64,128),7,dtype=np.int8)
    combined=np.concatenate([pack_ct(q),pack_ct(k),pack_ct(v)])
    decoded=unpack_ct(combined,128)
    assert np.array_equal(decoded,np.concatenate([q,k,v]))
    assert FUSIONS['wqkv']==('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj')
    assert FUSIONS['w12']==('mlp.gate_proj','mlp.up_proj')


def test_native_fused_shapes_and_headers():
    cfg=config();layout=shapes(cfg);p={};d={}
    assert (layout['wqkv']['N'],layout['wqkv']['K'])==(4096,2048)
    assert (layout['w12']['N'],layout['w12']['K'])==(12288,2048)
    assert (layout['down_proj']['N'],layout['down_proj']['K'])==(2048,6144)
    for group in layout.values():
        for part in group['parts']:
            base='model.layers.0.'+part['name'];N,K=part['N'],part['K']
            p[base+'.weight_packed']=dict(dtype='I32',shape=[N,K//8])
            p[base+'.weight_scale']=dict(dtype='BF16',shape=[N,K//128])
            p[base+'.weight_shape']=dict(dtype='I64',shape=[2])
            d[base+'.weight']=dict(dtype='BF16',shape=[N,K])
    assert validate_headers(cfg,p,d)==layout
    bad=copy.deepcopy(p);bad['model.layers.0.self_attn.q_proj.weight_g_idx']=dict(dtype='I32',shape=[2048])
    with pytest.raises(ValueError,match='metadata'):validate_headers(cfg,bad,d)
    bad=copy.deepcopy(d);bad['model.layers.0.self_attn.q_proj.weight']['dtype']='F16'
    with pytest.raises(ValueError,match='Dense'):validate_headers(cfg,p,bad)


@pytest.mark.parametrize('change',[dict(num_bits=3),dict(group_size=64),dict(symmetric=False),dict(actorder='group')])
def test_unsupported_quantization_rejected(change):
    cfg=config();cfg['quantization_config']['config_groups']['g']['weights'].update(change)
    with pytest.raises(ValueError):validate_config(cfg)


def test_marlin_permutation_fixture_and_inverse():
    p=marlin_permutation()
    assert p[:8].tolist()==[0,128,8,136,16,144,24,152]
    assert np.array_equal(np.sort(p),np.arange(1024))
    # Forward reference follows the published16x64 Marlin tile/interleave order, not CT bytes.
    N,K=128,256;codes=np.random.default_rng(1).integers(-8,8,(N,K),dtype=np.int8)
    logical=(codes.T.astype(np.int16)+8).astype(np.uint32)
    tiled=logical.reshape(K//16,16,N//16,16).transpose(0,2,1,3).reshape(K//16,N*16)
    reordered=tiled.reshape(-1,1024)[:,p].reshape(K//16,N*2,8)
    packed=(reordered << (np.arange(8,dtype=np.uint32)*4)).sum(-1,dtype=np.uint32).view(np.int32)
    assert np.array_equal(unpack_marlin(packed,N,K),codes)
    with pytest.raises(ValueError):unpack_marlin(packed,N+64,K)


@pytest.mark.parametrize('K',[128,256,6144])
def test_scale_group_axis_is_recovered(K):
    N=64;original=np.arange(N*(K//128),dtype=np.float32).reshape(N,K//128)
    p=scale_permutation(K)
    permuted=original.T.copy().reshape(-1,len(p))[:,p].reshape(K//128,N)
    assert np.array_equal(inverse_scales(permuted,N,K),original)


def test_fixed_numeric_rules_reject_large_and_nonfinite_errors():
    t=TOLERANCES['dense_bf16']
    assert passes(dict(relative_l2=.005,max_scaled_error=.8),t)
    assert not passes(dict(relative_l2=.02,max_scaled_error=.8),t)
    assert not passes(dict(relative_l2=.005,max_scaled_error=1.01),t)
    assert not passes(dict(relative_l2=float('nan'),max_scaled_error=0),t)


def test_invalid_packing_does_not_silently_pad_or_wrap():
    with pytest.raises(ValueError):pack_ct(np.array([[8]*8],dtype=np.int8))
    with pytest.raises(ValueError):pack_ct(np.zeros((2,7),dtype=np.int8))
    with pytest.raises(ValueError):unpack_ct(np.zeros((2,3),dtype=np.int32),16)
