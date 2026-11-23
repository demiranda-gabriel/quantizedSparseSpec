"""CPU-safe compressed-tensors/Marlin layout checks for the standalone P2.5 gate.

Marlin permutation reference follows the Apache-2.0 vLLM0.12 marlin_utils_test layout;
the GPU implementation is the installed vLLM binary, never a newly vendored kernel.
"""
from __future__ import annotations
import hashlib
import json
import math
import struct

FUSIONS={
    'wqkv':('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'),
    'o_proj':('self_attn.o_proj',),
    'w12':('mlp.gate_proj','mlp.up_proj'),
    'down_proj':('mlp.down_proj',),
}
TOLERANCES={
    'dense_bf16':dict(relative_l2=.01,rtol=.02,atol_rms=.02),
    'official_marlin':dict(relative_l2=.003,rtol=.005,atol_rms=.005),
}


def header(path):
    with path.open('rb') as fh:
        size=struct.unpack('<Q',fh.read(8))[0]
        if not 1<=size<=64*1024*1024:raise ValueError('Invalid safetensors header length')
        result=json.loads(fh.read(size))
    return {k:v for k,v in result.items() if k!='__metadata__'}


def stamp(path):
    st=path.stat();return dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)


def sha_file(path):
    sha=hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda:fh.read(8*1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def validate_config(cfg):
    q=cfg['quantization_config'];groups=q.get('config_groups',{})
    if q.get('quant_method')!='compressed-tensors' or q.get('format')!='pack-quantized' or len(groups)!=1:
        raise ValueError('Only one compressed-tensors pack-quantized group supported')
    group=next(iter(groups.values()));w=group['weights']
    if (w.get('num_bits'),w.get('group_size'),w.get('symmetric'),w.get('strategy'),w.get('type'))!=(4,128,True,'group','int'):
        raise ValueError('Require symmetric W4 group128 integer weights')
    if w.get('actorder') not in (None,'static') or group.get('input_activations') or group.get('output_activations'):
        raise ValueError('No activation quantization or group activation reordering allowed')
    if q.get('kv_cache_scheme') or cfg.get('attention_bias'):raise ValueError('KV quantization/bias not in this gate')


def shapes(cfg):
    h=cfg['hidden_size'];hd=cfg['head_dim'];q=cfg['num_attention_heads']*hd;kv=cfg['num_key_value_heads']*hd;i=cfg['intermediate_size']
    parts={'self_attn.q_proj':(q,h),'self_attn.k_proj':(kv,h),'self_attn.v_proj':(kv,h),
           'self_attn.o_proj':(h,q),'mlp.gate_proj':(i,h),'mlp.up_proj':(i,h),'mlp.down_proj':(h,i)}
    result={}
    for name,names in FUSIONS.items():
        dims=[parts[n] for n in names]
        if len({d[1] for d in dims})!=1:raise ValueError('Cannot fuse different input dimensions')
        N,K=sum(d[0] for d in dims),dims[0][1]
        if N%64 or K%128:raise ValueError('Unsupported Marlin alignment')
        result[name]=dict(N=N,K=K,parts=[dict(name=n,N=parts[n][0],K=parts[n][1]) for n in names])
    return result


def validate_headers(cfg,packed,dense):
    validate_config(cfg);layout=shapes(cfg)
    for layer in range(cfg['num_hidden_layers']):
        prefix=f'model.layers.{layer}.'
        for name in packed:
            if name.startswith(prefix) and any(x in name for x in ('weight_g_idx','weight_zero_point','input_scale','weight_global_scale')):
                raise ValueError(f'Unsupported quantization metadata:{name}')
        for group in layout.values():
            for part in group['parts']:
                base=prefix+part['name'];N,K=part['N'],part['K']
                for name,dt,shape in ((base+'.weight_packed','I32',[N,K//8]),
                                      (base+'.weight_scale','BF16',[N,K//128]),
                                      (base+'.weight_shape','I64',[2])):
                    entry=packed.get(name)
                    if entry is None or (entry['dtype'],entry['shape'])!=(dt,shape):raise ValueError(f'Packed tensor mismatch:{name}')
                entry=dense.get(base+'.weight')
                if entry is None or (entry['dtype'],entry['shape'])!=('BF16',[N,K]):raise ValueError(f'Dense tensor mismatch:{base}')
    return layout


def unpack_ct(packed,columns):
    import numpy as np
    if packed.dtype!=np.int32 or packed.ndim!=2 or packed.shape[1]*8!=columns:
        raise ValueError('Expected exact [N,K/8] int32 compressed-tensors matrix')
    words=packed.astype(np.uint32)
    codes=((words[...,None] >> (np.arange(8,dtype=np.uint32)*4)) & 15).reshape(packed.shape[0],columns)
    return (codes.astype(np.int16)-8).astype(np.int8)


def pack_ct(codes):
    import numpy as np
    if codes.dtype!=np.int8 or codes.ndim!=2 or codes.shape[1]%8 or codes.min() < -8 or codes.max()>7:
        raise ValueError('Expected signed int4 codes in an int8 [N,K] matrix')
    shifted=(codes.astype(np.int16)+8).astype(np.uint32).reshape(codes.shape[0],-1,8)
    return (shifted << (np.arange(8,dtype=np.uint32)*4)).sum(-1,dtype=np.uint32).view(np.int32)


def marlin_permutation():
    import numpy as np
    values=[]
    for lane in range(32):
        col=lane//4;row=2*(lane%4)
        tile=[16*r+col+8*block for block in (0,1) for r in (row,row+1,row+8,row+9)]
        for block in range(4):values.extend(v+256*block for v in tile)
    return np.asarray(values).reshape(-1,8)[:,[0,2,4,6,1,3,5,7]].reshape(-1)


def unpack_marlin(packed,N,K):
    import numpy as np
    if packed.dtype!=np.int32 or packed.shape!=(K//16,N*2) or K%128 or N%64:
        raise ValueError('Unexpected Marlin W4A16 matrix shape')
    # Each Marlin word packs eight unsigned codes along its final dimension.
    values=((packed.astype(np.uint32)[...,None] >> (np.arange(8,dtype=np.uint32)*4)) & 15).reshape(K//16,N*16)
    values=values.reshape(-1,1024)[:,np.argsort(marlin_permutation())]
    logical=values.reshape(K//16,N//16,16,16).transpose(0,2,1,3).reshape(K,N)
    return (logical.T.astype(np.int16)-8).astype(np.int8)


def scale_permutation(K,group=128):
    import numpy as np
    if group<K:return np.array([i+8*j for i in range(8) for j in range(8)])
    return np.array([2*i+j for i in range(4) for j in (0,1,8,9,16,17,24,25)])


def inverse_scales(permuted,N,K,group=128):
    import numpy as np
    p=scale_permutation(K,group)
    if permuted.shape!=(K//group,N):raise ValueError('Unexpected permuted scale shape')
    return permuted.reshape(-1,len(p))[:,np.argsort(p)].reshape(K//group,N).T.copy()


def passes(metrics,tolerance):
    return all(math.isfinite(v) for v in metrics.values()) and metrics['relative_l2']<=tolerance['relative_l2'] and metrics['max_scaled_error']<=1.
