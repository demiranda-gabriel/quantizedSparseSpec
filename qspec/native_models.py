"""CPU model defaults, pinned geometry and conservative native memory planning."""
from __future__ import annotations
import json
import math
from pathlib import Path

DEFAULT_MODEL='Qwen/Qwen3-1.7B'
SUPPORTED_MODELS=(DEFAULT_MODEL,'Qwen/Qwen3-8B')
SHAPE_KEYS=('num_hidden_layers','num_key_value_heads','num_attention_heads','head_dim',
            'vocab_size','hidden_size','intermediate_size','max_position_embeddings')


def model_output(project,kind,model):
    if model not in SUPPORTED_MODELS:raise ValueError(f'Unsupported native experiment model:{model}')
    return Path(project)/'results/P2'/(kind if model==DEFAULT_MODEL else kind+'_8b')


def model_checkpoint(project,model):
    if model not in SUPPORTED_MODELS:raise ValueError(f'Unsupported native experiment model:{model}')
    return Path(project)/'models'/model.split('/')[-1]/'gptq-w4g128'


def cached_config(project,model,revision):
    cache=Path(project)/'hf_cache/hub'/('models--'+model.replace('/','--'))
    if (cache/'refs/main').read_text().strip()!=revision:raise ValueError('Native loader revision differs from manifest')
    cfg=json.loads((cache/'snapshots'/revision/'config.json').read_text())
    return cfg


def score_tile_guard(shape,ks):
    """Mirror pinned backend.py's selector; reject its known undersized score-tile range.

    Score LogitsTransform saves only qo_idx==0, so a second packed-Q tile cannot repair it.
    The unchanged source needs its GPU reference gate even outside this rejected range.
    """
    q=shape['num_attention_heads'];kv=shape['num_key_value_heads']
    if q%kv:raise ValueError('Nonintegral GQA ratio')
    result=[]
    for k in sorted(set(ks)):
        packed=(k+1)*(q//kv);tile=32 if packed<=48 else 64
        if packed>tile:raise ValueError(f'Native score tile too small: k={k}, packed_Q={packed}, CTA_TILE_Q={tile}; use k=4/12 for Qwen3-8B or separately gate a corrected native variant')
        result.append(dict(k=k,packed_queries=packed,score_tile=tile))
    return result


def memory_components(cfg,batch,k):
    L=cfg['num_hidden_layers'];h=cfg['hidden_size'];i=cfg['intermediate_size'];d=cfg['head_dim']
    kv=cfg['num_key_value_heads'];q=cfg['num_attention_heads']*d;v=cfg['vocab_size']
    linear=L*(h*(q+2*kv*d)+h*q+3*h*i)
    norms=L*(2*h+2*d)+h
    target=2*(linear+norms+(1 if cfg.get('tie_word_embeddings') else 2)*v*h)
    conservative_target=2*(linear+norms+2*v*h)
    packed=linear//2+linear//128*2
    metadata=3*L*kv*(512*1024*4+512*1024*2)
    spec=10 if k+1<10 else math.ceil((k+1)/4)*4
    requests=batch*(spec*v*4+L*kv*6144*4)
    temporary=max(256,batch*(k+1))*v*10
    minimum=metadata+requests+temporary+3*512*1024**2
    # During native merge both torch.cat and the destination Linear coexist with source weights.
    merge_transient=2*2*max(h*(q+2*kv*d),2*i*h)
    return dict(target_bytes=target,conservative_target_bytes=conservative_target,packed_bytes=packed,
        kv_bytes_per_token=4*L*kv*d,metadata_bytes=metadata,request_bytes=requests,
        temporary_bytes=temporary,minimum_reserve_bytes=minimum,merge_extra_bytes=merge_transient)


def memory_cell(cfg,batch,context,k=4,total_bytes=40_000_000_000,mem_fraction=.85,reserve_bytes=5*1024**3):
    from .native_scaling import requirements
    c=memory_components(cfg,batch,k);needed=requirements(batch,context,256,32,k)['tokens']
    nominal=16_000_000_000 if cfg['hidden_size']==4096 else 3_400_000_000
    native_pages=int((total_bytes*mem_fraction-nominal)//c['kv_bytes_per_token'])
    charge=c['conservative_target_bytes']+c['packed_bytes']+reserve_bytes
    aligned_pages=int((total_bytes*mem_fraction-charge)//c['kv_bytes_per_token'])
    # Native allocates its entire computed pool. Metadata and graphs must fit in remaining physical RAM.
    native_headroom=total_bytes*(1-mem_fraction)-(c['target_bytes']-nominal)
    index=needed<512*1024
    return dict(batch=batch,context=context,required_tokens=needed,native_pool_tokens=native_pages,
        aligned_pool_tokens=aligned_pages,index_fits=index,
        native_pool_fits=needed<native_pages,native_headroom_fits=native_headroom>=c['minimum_reserve_bytes'],
        native_planning_fit=index and needed<native_pages and native_headroom>=c['minimum_reserve_bytes'],
        aligned_planning_fit=index and needed<aligned_pages and reserve_bytes>=c['minimum_reserve_bytes'],
        selected_tokens_per_request=max(128,math.ceil((context+320)*.05)),**c)


def audit_native_checkpoint(project,model,revision,cfg):
    """Header-only check of every native state key before QKV/gate-up fusion."""
    from .checkpoint_shards import inventory
    if cfg.get('model_type')!='qwen3' or cfg.get('hidden_act')!='silu' or cfg.get('attention_bias') or cfg.get('rope_scaling') or cfg.get('use_sliding_window'):
        raise ValueError('Unreviewed native model architecture variant')
    snapshot=Path(project)/'hf_cache/hub'/('models--'+model.replace('/','--'))/'snapshots'/revision
    files,headers=inventory(snapshot)
    h=cfg['hidden_size'];d=cfg['head_dim'];q=cfg['num_attention_heads']*d;kv=cfg['num_key_value_heads']*d;i=cfg['intermediate_size']
    expected={'model.embed_tokens.weight':[cfg['vocab_size'],h],'model.norm.weight':[h]}
    if not cfg.get('tie_word_embeddings') or 'lm_head.weight' in headers:expected['lm_head.weight']=[cfg['vocab_size'],h]
    for layer in range(cfg['num_hidden_layers']):
        prefix=f'model.layers.{layer}.'
        parts={'self_attn.q_proj.weight':[q,h],'self_attn.k_proj.weight':[kv,h],'self_attn.v_proj.weight':[kv,h],
            'self_attn.o_proj.weight':[h,q],'self_attn.q_norm.weight':[d],'self_attn.k_norm.weight':[d],
            'mlp.gate_proj.weight':[i,h],'mlp.up_proj.weight':[i,h],'mlp.down_proj.weight':[h,i],
            'input_layernorm.weight':[h],'post_attention_layernorm.weight':[h]}
        expected.update({prefix+n:s for n,s in parts.items()})
    if set(headers)!=set(expected):raise ValueError(f'Native checkpoint state-key mismatch: missing={set(expected)-set(headers)}, extra={set(headers)-set(expected)}')
    for name,shape in expected.items():
        if headers[name]['shape']!=shape or headers[name]['dtype']!='BF16':raise ValueError(f'Native checkpoint tensor differs:{name}')
    return dict(status='PASS_headers_only',tensor_count=len(headers),shard_count=len(set(files['tensors'].values())),
        stored_tensor_bytes=sum(math.prod(e['shape'])*2 for e in headers.values()),
        scope='All native state keys/shapes/dtypes; no tensor values/model/CUDA loaded. Runtime and output equivalence remain ungated.')
