"""Aligned W4 draft view, also emitted verbatim as serve/model/w4_draft.py in P2.7.

CPU-testable components do not initialize CUDA. Production construction requires a fully
validated P2.5 artifact; reference backends are test-only and cannot authorize a GPU run.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

LAYOUT='vllm0.12.Marlin.W4A16.uint4b8.g128.TP1'
PROJECTIONS=('wqkv','o_proj','w12','down_proj')
ATTRS={'wqkv':('self_attn','wqkv'),'o_proj':('self_attn','o_proj'),
       'w12':('mlp','w12'),'down_proj':('mlp','down_proj')}
TOLERANCES={'dense_bf16':dict(relative_l2=.01,rtol=.02,atol_rms=.02),
            'official_marlin':dict(relative_l2=.003,rtol=.005,atol_rms=.005)}


def _fp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _json(path):return json.loads(Path(path).read_text())


def _value(config,*names):
    for name in names:
        if isinstance(config,dict) and name in config:return config[name]
        if hasattr(config,name):return getattr(config,name)
    raise ValueError(f'Missing model dimension:{names}')


def projection_layout(config):
    h=int(_value(config,'hidden_size','dim'));d=int(_value(config,'head_dim'))
    q=int(_value(config,'num_attention_heads','num_qo_heads'))*d
    kv=int(_value(config,'num_key_value_heads','num_kv_heads'))*d
    i=int(_value(config,'intermediate_size'))
    return {'wqkv':(q+2*kv,h),'o_proj':(h,q),'w12':(2*i,h),'down_proj':(h,i)}


def fusion_parts(config):
    h=int(_value(config,'hidden_size','dim'));d=int(_value(config,'head_dim'))
    q=int(_value(config,'num_attention_heads','num_qo_heads'))*d;kv=int(_value(config,'num_key_value_heads','num_kv_heads'))*d
    i=int(_value(config,'intermediate_size'))
    return {'wqkv':[dict(name='self_attn.q_proj',N=q,K=h),dict(name='self_attn.k_proj',N=kv,K=h),dict(name='self_attn.v_proj',N=kv,K=h)],
            'o_proj':[dict(name='self_attn.o_proj',N=h,K=q)],
            'w12':[dict(name='mlp.gate_proj',N=i,K=h),dict(name='mlp.up_proj',N=i,K=h)],
            'down_proj':[dict(name='mlp.down_proj',N=h,K=i)]}


@dataclass(frozen=True)
class ValidatedManifest:
    path: Path
    plan_fingerprint: str
    layer_paths: tuple[Path,...]
    layout: dict
    rows: tuple[int,...]
    packed_bytes: int
    abi_binary_sha256: str
    source_revision: str
    torch_version: str
    cuda_version: str


def load_manifest(path,config,required_rows):
    """Validate completed full-model P2.5 proof and every layer's byte/shape identity on CPU."""
    path=Path(path).resolve();root=path.parent;m=_json(path);plan=_json(root/'plan.json');summary=_json(root/'summary.json')
    if _fp({k:v for k,v in plan.items() if k!='fingerprint'})!=plan.get('fingerprint'):raise ValueError('Corrupt P2.5 plan')
    fp=plan['fingerprint'];cfg=plan['config'];layers=int(_value(config,'num_hidden_layers','num_layers'))
    if m.get('layout')!=LAYOUT or m.get('plan_fingerprint')!=fp or not m.get('full_model_artifact'):
        raise ValueError('Require full-model P2.5 Marlin artifact')
    if summary.get('status')!='PASS' or summary.get('fingerprint')!=fp or not summary.get('full_model_artifact'):
        raise ValueError('Full P2.5 GPU gate has not passed')
    expected=list(range(layers))
    if cfg.get('layers')!=expected or cfg.get('total_model_layers')!=layers or summary.get('completed_layers')!=expected:
        raise ValueError('Layer coverage mismatch')
    if cfg.get('tolerances')!=TOLERANCES:raise ValueError('Unrecognized/changed numerical tolerances')
    source=cfg.get('source_quantization',{})
    if (source.get('num_bits'),source.get('group_size'),source.get('symmetric'))!=(4,128,True):
        raise ValueError('Unsupported quantization provenance')
    rows=tuple(sorted(cfg['rows']))
    if not rows or any(type(x) is not int or x<=0 for x in rows) or not set(required_rows)<=set(rows):
        raise ValueError('Requested draft row count lacks a P2.5 numerical/graph gate')
    layout=projection_layout(config)
    if set(cfg['layout'])!=set(PROJECTIONS) or set(m.get('fusion_layout',{}))!=set(PROJECTIONS):raise ValueError('Projection set mismatch')
    for name,(N,K) in layout.items():
        if N%64 or K%128 or (cfg['layout'][name]['N'],cfg['layout'][name]['K'])!=(N,K):raise ValueError('Model/projection geometry mismatch')
        if cfg['layout'][name].get('parts')!=fusion_parts(config)[name]:raise ValueError('Native fusion order/parts mismatch')
        if m['fusion_layout'][name]!=cfg['layout'][name]:raise ValueError('Manifest fusion layout differs from gate')
    binaries=[v['sha256'] for p,v in cfg['artifacts'].items() if p.endswith('/vllm/_C.abi3.so')]
    if len(binaries)!=1:raise ValueError('Missing/ambiguous Marlin binary identity')
    if set(m['layers'])!={str(i) for i in expected}:raise ValueError('Manifest layer list differs')
    paths=[];storage=0;runtime_versions=None
    for layer in expected:
        entry=m['layers'][str(layer)];p=Path(entry['path']).resolve()
        if not p.is_relative_to(root) or p.name!='marlin_weights.safetensors':raise ValueError('Layer artifact outside manifest bundle')
        if p.stat().st_size!=entry['bytes'] or _sha(p)!=entry['sha256']:raise ValueError('Repacked layer artifact changed')
        result=_json(p.parent/'result.json')
        if result.get('gate')!='PASS' or result.get('layer')!=layer or result.get('fingerprint')!=fp or result.get('configuration')!=cfg:
            raise ValueError('Missing/incompatible layer GPU gate')
        if result.get('artifact')!=entry:raise ValueError('Layer result artifact differs from manifest')
        runtime=result.get('runtime',{})
        if runtime.get('vllm')!='0.12.0' or runtime.get('capability')!=[8,0] or runtime.get('use_atomic_add') is not False or runtime.get('use_fp32_reduce') is not True:
            raise ValueError('Unsupported GPU/Marlin execution proof')
        versions=(runtime.get('torch'),runtime.get('cuda'))
        if not all(isinstance(v,str) and v for v in versions):raise ValueError('Missing runtime ABI versions')
        if runtime_versions is not None and versions!=runtime_versions:raise ValueError('Mixed runtime ABI proofs')
        runtime_versions=versions
        with p.open('rb') as f:
            size=struct.unpack('<Q',f.read(8))[0]
            if not 0<size<=1024*1024:raise ValueError('Invalid layer header')
            header=json.loads(f.read(size))
        metadata=header.pop('__metadata__',{})
        if metadata.get('layout')!=LAYOUT or metadata.get('plan_fingerprint')!=fp or metadata.get('layer')!=str(layer):
            raise ValueError('Repacked tensor metadata differs')
        wanted={name+suffix for name in PROJECTIONS for suffix in ('.weight_packed','.weight_scale')}
        if set(header)!=wanted:raise ValueError('Unexpected repacked tensors')
        for name,(N,K) in layout.items():
            for suffix,dtype,shape in (('.weight_packed','I32',[K//16,N*2]),('.weight_scale','BF16',[K//128,N])):
                tensor=header[name+suffix]
                if tensor['dtype']!=dtype or tensor['shape']!=shape:raise ValueError('Marlin tensor geometry/dtype mismatch')
                lo,hi=tensor['data_offsets']
                expected_bytes=math.prod(shape)*(4 if dtype=='I32' else 2)
                if hi-lo!=expected_bytes or not 0<=lo<hi<=p.stat().st_size-8-size:raise ValueError('Invalid Marlin tensor extent')
                storage+=expected_bytes
        checks=result.get('checks',[])
        if len(checks)!=4 or {c['projection'] for c in checks}!=set(PROJECTIONS):raise ValueError('Incomplete projection gates')
        for check in checks:
            N,K=layout[check['projection']]
            if (check.get('N'),check.get('K'))!=(N,K):raise ValueError('Gate projection geometry differs')
            if not all(check.get(k) is True for k in ('dense_weight_exact','official_packed_exact','code_round_trip_exact','scale_inverse_exact')):
                raise ValueError('Exact repack checks incomplete')
            outputs=check.get('output_checks',[])
            for row in required_rows:
                for case in ('random','changed_input_graph'):
                    found=[c for c in outputs if c.get('rows')==row and c.get('case')==case]
                    if len(found)!=1:raise ValueError('Missing/duplicate numerical or changed-input graph check')
                    for reference,tol in TOLERANCES.items():
                        metrics=found[0][reference]
                        if not all(math.isfinite(x) and x>=0 for x in metrics.values()) or metrics['relative_l2']>tol['relative_l2'] or metrics['max_scaled_error']>1:
                            raise ValueError('Saved numerical checks exceed declared tolerance')
        paths.append(p)
    return ValidatedManifest(path,fp,tuple(paths),layout,rows,storage,binaries[0],str(m.get('source_model_revision','unknown')),*runtime_versions)


class MarlinBackend:
    test_only=False
    def __init__(self,manifest):
        import vllm
        import vllm._C as binary
        from vllm import _custom_ops
        from vllm.scalar_type import scalar_types
        if vllm.__version__!='0.12.0' or not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,0):
            raise RuntimeError('Production backend requires gated vLLM0.12/SM80 CUDA')
        if torch.__version__!=manifest.torch_version or torch.version.cuda!=manifest.cuda_version:raise RuntimeError('Live Torch/CUDA differs from GPU gate')
        if _sha(binary.__file__)!=manifest.abi_binary_sha256:raise RuntimeError('Live Marlin binary differs from GPU gate')
        self.ops=_custom_ops;self.weight_type=scalar_types.uint4b8
    def prepare(self,module):
        if module.weight_packed.device.type!='cuda':raise ValueError('Marlin weights must be CUDA resident')
        sms=torch.cuda.get_device_properties(module.weight_packed.device).multi_processor_count
        module.register_buffer('workspace',torch.zeros(sms,dtype=torch.int32,device=module.weight_packed.device))
    def run(self,module,x,out):
        return self.ops.gptq_marlin_gemm(x,out,module.weight_packed,None,module.weight_scale,None,None,
            module.empty_indices,module.empty_indices,module.empty_indices,module.workspace,self.weight_type,
            x.shape[0],module.out_features,module.in_features,True,False,True,False)


class ReferenceDequantBackend:
    """Inject a CPU decoder for tests. Never accepted by the production runner."""
    test_only=True
    def __init__(self,decoder):self.decoder=decoder
    def prepare(self,module):
        weight=self.decoder(module.weight_packed,module.weight_scale,module.out_features,module.in_features)
        if weight.device.type!='cpu' or weight.dtype!=torch.bfloat16:raise ValueError('Reference decoder must produce CPU BF16')
        module.register_buffer('reference_weight',weight)
    def run(self,module,x,out):return torch.mm(x,module.reference_weight.T,out=out)


class PackedDraftLinear(torch.nn.Module):
    def __init__(self,packed,scales,N,K,rows,backend):
        super().__init__()
        if packed.dtype!=torch.int32 or packed.shape!=(K//16,N*2) or scales.dtype!=torch.bfloat16 or scales.shape!=(K//128,N):
            raise ValueError('Bad packed projection format')
        if N%64 or K%128 or not rows or any(type(r) is not int or r<=0 for r in rows):raise ValueError('Unsupported packed projection shape/rows')
        self.in_features=K;self.out_features=N;self.bias=None;self.backend=backend;self.allowed_rows=tuple(sorted(set(rows)))
        self.register_buffer('weight_packed',packed);self.register_buffer('weight_scale',scales)
        self.register_buffer('empty_indices',torch.empty(0,dtype=torch.int32,device=packed.device))
        for row in self.allowed_rows:self.register_buffer(f'output_{row}',torch.empty((row,N),dtype=torch.bfloat16,device=packed.device))
        backend.prepare(self)
    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=self.in_features or x.shape[0] not in self.allowed_rows:
            raise ValueError('Ungated W4 input shape; no silent fallback')
        if x.dtype!=torch.bfloat16 or x.device!=self.weight_packed.device or not x.is_contiguous():raise ValueError('W4 requires contiguous matching BF16 activation device')
        out=getattr(self,f'output_{x.shape[0]}')
        result=self.backend.run(self,x,out)
        if result.data_ptr()!=out.data_ptr():raise RuntimeError('Backend did not honor persistent output')
        return result


def target_snapshot(model,include_bytes=True):
    parameters={}
    for name,p in model.named_parameters(remove_duplicate=False):
        item=(id(p),p.data_ptr(),str(p.dtype),tuple(p.shape))
        if include_bytes:
            h=hashlib.sha256();raw=p.detach().contiguous().view(torch.uint8).reshape(-1)
            for start in range(0,raw.numel(),1024*1024):h.update(raw[start:start+1024*1024].cpu().numpy().tobytes())
            item+= (h.hexdigest(),)
        parameters[name]=item
    registries={name:(id(m),id(m._modules),tuple((k,id(v)) for k,v in m._modules.items())) for name,m in model.named_modules()}
    return dict(parameters=parameters,registries=registries)


def assert_target_unchanged(model,snapshot,include_bytes=True):
    if target_snapshot(model,include_bytes)!=snapshot:raise RuntimeError('BF16 target identity, registry or bytes changed')


def _detached(module):
    result=copy.copy(module)
    for name,value in module.__dict__.items():
        if isinstance(value,(dict,set)):setattr(result,name,value.copy())
    return result


def build_detached_view(target,linear_factory,snapshot=None):
    before=snapshot if snapshot is not None else target_snapshot(target,True);view=_detached(target);blocks=[]
    for index,block in enumerate(target.layers):
        b=_detached(block);b.self_attn=_detached(block.self_attn);b.mlp=_detached(block.mlp)
        for name,(parent,attribute) in ATTRS.items():
            old=getattr(getattr(block,parent),attribute)
            if not isinstance(old,torch.nn.Linear) or old.weight.dtype!=torch.bfloat16 or old.bias is not None:
                raise ValueError('Target must have merged bias-free BF16 projections')
            new=linear_factory(index,name,old)
            if not isinstance(new,torch.nn.Module):raise TypeError('Linear factory did not return a module')
            setattr(getattr(b,parent),attribute,new)
        blocks.append(b)
    view.layers=torch.nn.ModuleList(blocks)
    assert_target_unchanged(target,before,True)
    if view is target or view._modules is target._modules or view.layers is target.layers:raise RuntimeError('Aliased view container')
    for old,new in zip(target.layers,view.layers):
        for a,b in ((old,new),(old.self_attn,new.self_attn),(old.mlp,new.mlp)):
            if a is b or a._modules is b._modules:raise RuntimeError('Aliased projection registry')
    if view.kv_cache is not target.kv_cache:raise RuntimeError('View must share target-history KVPool')
    return view


class AlignedWeightRoleDispatcher:
    def __init__(self,target,draft,after_construct=None):
        if target.kv_cache is not draft.kv_cache or target.device!=draft.device:raise ValueError('Role wrappers must share KV/device')
        self.target=target;self.draft=draft;self._selected=None;self._registered=None
        self.after_construct=after_construct
    def set_request_roles(self,roles):
        weights=set()
        for role in roles:
            name=role.name if hasattr(role,'name') else role
            if name not in ('NORMAL','DRAFT','VERIFY','STALL'):raise ValueError('Unknown request role')
            if name!='STALL':weights.add('draft' if name=='DRAFT' else 'target')
        if len(weights)!=1:raise ValueError('Mixed or empty weight roles; no silent fallback')
        if self._registered is not None:raise RuntimeError('Previous role inputs have not been consumed')
        self._selected=self.draft if weights=={'draft'} else self.target
    def register_input(self,**kwargs):
        if self._selected is None or self._registered is not None:raise RuntimeError('Select a role once before registration')
        self._selected.register_input(**kwargs);self._registered=self._selected
    def __call__(self,**kwargs):
        if self._registered is None or self._selected is not self._registered:raise RuntimeError('Unregistered/stale role')
        executor=self._registered;self._registered=None
        return executor(**kwargs)
    @property
    def kv_cache(self):return self.target.kv_cache
    @property
    def device(self):return self.target.device
    @property
    def num_total_tokens(self):return int(self.target.num_total_tokens)+int(self.draft.num_total_tokens)
    @property
    def num_captured_tokens(self):return int(self.target.num_captured_tokens)+int(self.draft.num_captured_tokens)
    @property
    def num_padded_tokens(self):return int(self.target.num_padded_tokens)+int(self.draft.num_padded_tokens)
    @property
    def captured_bsz(self):return self.target.captured_bsz


@dataclass(frozen=True)
class ResourceBudget:
    manifest: ValidatedManifest
    mode: str
    batch: int
    stride: int
    reserved_model_bytes: int
    target_bytes: int
    packed_bytes: int
    reserve_bytes: int
    minimum_reserve_bytes: int


def reserve_w4_resources(manifest,model_config,max_batch_size,spec_stride,mode='w4',reserve_bytes=4*1024**3):
    if mode not in ('w4','bf16_control','bf16_full') or max_batch_size<=0 or not 1<=spec_stride<=12:raise ValueError('Unsupported aligned prototype configuration')
    proof=load_manifest(manifest,model_config,(max_batch_size,))
    L=int(_value(model_config,'num_hidden_layers','num_layers'));kv=int(_value(model_config,'num_key_value_heads','num_kv_heads'))
    h=int(_value(model_config,'hidden_size','dim'));D=int(_value(model_config,'head_dim'));vocab=int(_value(model_config,'vocab_size'))
    i=int(_value(model_config,'intermediate_size'));q=int(_value(model_config,'num_attention_heads','num_qo_heads'))*D
    linear=h*(q+2*kv*D)+q*h+3*h*i
    target=2*(L*(linear+2*h+2*D)+2*vocab*h+h) # conservatively untied embedding/head
    metadata=3*L*kv*(512*1024*4+512*1024*2)
    max_spec=10 if spec_stride+1<10 else math.ceil((spec_stride+1)/4)*4
    requests=max_batch_size*(max_spec*vocab*4+L*kv*6144*4)
    temporary=max(256,max_batch_size*(spec_stride+1))*vocab*10
    minimum=metadata+requests+temporary+3*512*1024**2 # wrapper, role graphs, remaining headroom
    if reserve_bytes<minimum:raise ValueError(f'Resource reserve below conservative minimum:{reserve_bytes}<{minimum}')
    return ResourceBudget(proof,mode,max_batch_size,spec_stride,target+proof.packed_bytes+reserve_bytes,target,proof.packed_bytes,reserve_bytes,minimum)


def make_aligned_w4_dispatcher(target,kv_pool,budget,graph_enabled,prefill_query_cap=256):
    """Production constructor; separate weights/graphs, shared BF16 target-history KV."""
    if not graph_enabled:raise ValueError('Initial production prototype requires gated CUDA graph mode')
    if target.kv_cache is not kv_pool:raise ValueError('Target KVPool not attached')
    backend=MarlinBackend(budget.manifest) if budget.mode=='w4' else None
    tensors={}
    if backend is not None:
        from safetensors import safe_open
        for index,path in enumerate(budget.manifest.layer_paths):
            with safe_open(str(path),framework='pt',device='cpu') as f:
                tensors[index]={name:(f.get_tensor(name+'.weight_packed').to(target.device),f.get_tensor(name+'.weight_scale').to(target.device)) for name in PROJECTIONS}
    def factory(index,name,original):
        if backend is None:return original
        N,K=budget.manifest.layout[name];packed,scales=tensors[index][name]
        return PackedDraftLinear(packed,scales,N,K,(budget.batch,),backend)
    before=target_snapshot(target,True);view=build_detached_view(target,factory,before)
    from serve.model.graph_model import CUDAGraphModelWrapper
    t=CUDAGraphModelWrapper(target);d=CUDAGraphModelWrapper(view)
    t.max_padded_ratio=d.max_padded_ratio=1.
    target_banks=sorted({budget.batch,budget.batch*(budget.stride+1),prefill_query_cap})
    t.capture(target_banks)
    d.capture([budget.batch])
    if t.captured_bsz.tolist()!=target_banks or d.captured_bsz.tolist()!=[budget.batch]:raise RuntimeError('Required role graph bank was not captured')
    assert_target_unchanged(target,before,True)
    free,total=torch.cuda.mem_get_info()
    if free<1024**3:raise RuntimeError('Less than1GiB remaining after role capture')
    result=AlignedWeightRoleDispatcher(t,d)
    result.budget=budget;result.target_weight_snapshot=before
    result.role_banks=dict(target=target_banks,draft=[budget.batch])
    result.capture_memory=dict(free_bytes=free,total_bytes=total)
    return result
