"""P2.7 CPU gates: proof rejection, quantized reference routing and target isolation."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from qspec.marlin_gate import marlin_permutation,scale_permutation
from qspec.w4_draft import (LAYOUT,TOLERANCES,AlignedWeightRoleDispatcher,PackedDraftLinear,
    ReferenceDequantBackend,assert_target_unchanged,build_detached_view,load_manifest,
    fusion_parts,projection_layout,reserve_w4_resources,target_snapshot)
from qspec.w4_overlay import implementation_patch,materialize_overlay


def fp(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_config():
    return dict(hidden_size=128,head_dim=64,num_attention_heads=2,num_key_value_heads=2,
                intermediate_size=256,num_hidden_layers=2,vocab_size=64)


class TinyAttention(torch.nn.Module):
    def __init__(self,h):
        super().__init__();self.wqkv=torch.nn.Linear(h,3*h,bias=False);self.o_proj=torch.nn.Linear(h,h,bias=False)
        self.q_norm=torch.nn.LayerNorm(64);self.k_norm=torch.nn.LayerNorm(64)
    def forward(self,x):return self.o_proj(self.wqkv(x)[:,:x.shape[-1]].contiguous())


class TinyMLP(torch.nn.Module):
    def __init__(self,h,i):
        super().__init__();self.w12=torch.nn.Linear(h,2*i,bias=False);self.down_proj=torch.nn.Linear(i,h,bias=False)
    def forward(self,x):
        gate,up=self.w12(x).chunk(2,-1);return self.down_proj(torch.nn.functional.silu(gate)*up)


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__();self.input_layernorm=torch.nn.LayerNorm(128);self.self_attn=TinyAttention(128)
        self.post_attention_layernorm=torch.nn.LayerNorm(128);self.mlp=TinyMLP(128,256)
    def forward(self,x):
        x=x+self.self_attn(self.input_layernorm(x));return x+self.mlp(self.post_attention_layernorm(x))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.config=tiny_config();self.embed_tokens=torch.nn.Embedding(64,128)
        self.layers=torch.nn.ModuleList([TinyBlock(),TinyBlock()]);self.norm=torch.nn.LayerNorm(128)
        self.lm_head=torch.nn.Linear(128,64,bias=False);self.lm_head.weight=self.embed_tokens.weight
        self.kv_cache=SimpleNamespace(phase=0);self.to(dtype=torch.bfloat16);self.eval()
    @property
    def device(self):return self.embed_tokens.weight.device
    def forward(self,ids):
        x=self.embed_tokens(ids)
        for layer in self.layers:x=layer(x)
        return self.lm_head(self.norm(x))


def encode(weight):
    N,K=weight.shape;groups=weight.float().reshape(N,-1,128)
    scales=(groups.abs().amax(-1)/7).clamp_min(1e-4).to(torch.bfloat16)
    codes=(groups/scales.float()[...,None]).round().clamp(-8,7).to(torch.int8).reshape(N,K).numpy()
    logical=(codes.T.astype(np.int16)+8).astype(np.uint32)
    tiled=logical.reshape(K//16,16,N//16,16).transpose(0,2,1,3).reshape(K//16,N*16)
    reordered=tiled.reshape(-1,1024)[:,marlin_permutation()].reshape(K//16,N*2,8)
    packed=(reordered << (np.arange(8,dtype=np.uint32)*4)).sum(-1,dtype=np.uint32).view(np.int32)
    perm=scale_permutation(K);sp=scales.float().T.numpy().copy().reshape(-1,len(perm))[:,perm].reshape(K//128,N)
    return torch.from_numpy(packed),torch.from_numpy(sp).to(torch.bfloat16)


def decode(packed,scales,N,K):
    from qspec.marlin_gate import unpack_marlin,inverse_scales
    codes=torch.from_numpy(unpack_marlin(packed.numpy(),N,K)).float()
    original=torch.from_numpy(inverse_scales(scales.float().numpy(),N,K))
    return (codes*original.repeat_interleave(128,dim=1)).to(torch.bfloat16)


@pytest.fixture
def bundle(tmp_path):
    torch.manual_seed(1);model=TinyModel();layout=projection_layout(model.config);rows=[2,8]
    abi=tmp_path/'vllm/_C.abi3.so';abi.parent.mkdir();abi.write_bytes(b'CPU fixture, not a production binary')
    gate_layout={n:dict(N=N,K=K,parts=fusion_parts(model.config)[n]) for n,(N,K) in layout.items()}
    cfg=dict(layers=[0,1],total_model_layers=2,rows=rows,layout=gate_layout,tolerances=copy.deepcopy(TOLERANCES),
             source_quantization=dict(num_bits=4,group_size=128,symmetric=True),artifacts={str(abi):dict(sha256=sha(abi))})
    plan=dict(config=cfg,source_hashes={});plan['fingerprint']=fp(plan)
    manifest=dict(layout=LAYOUT,plan_fingerprint=plan['fingerprint'],full_model_artifact=True,
                  source_model_revision='unknown',fusion_layout=gate_layout,layers={})
    from qspec.w4_draft import ATTRS
    for i,block in enumerate(model.layers):
        tensors={}
        for name,(parent,attribute) in ATTRS.items():
            packed,scales=encode(getattr(getattr(block,parent),attribute).weight.detach())
            tensors[name+'.weight_packed']=packed;tensors[name+'.weight_scale']=scales
        folder=tmp_path/f'layer_{i:03}';folder.mkdir();path=folder/'marlin_weights.safetensors'
        save_file(tensors,str(path),metadata=dict(layout=LAYOUT,plan_fingerprint=plan['fingerprint'],layer=str(i)))
        artifact=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size);manifest['layers'][str(i)]=artifact
        checks=[]
        for name,(N,K) in layout.items():
            outputs=[dict(rows=r,case=case,**{ref:dict(relative_l2=0.,max_scaled_error=0.) for ref in TOLERANCES}) for r in rows for case in ('random','changed_input_graph')]
            checks.append(dict(projection=name,N=N,K=K,dense_weight_exact=True,official_packed_exact=True,
                               code_round_trip_exact=True,scale_inverse_exact=True,output_checks=outputs))
        write(folder/'result.json',dict(gate='PASS',layer=i,fingerprint=plan['fingerprint'],configuration=cfg,artifact=artifact,
              checks=checks,runtime=dict(vllm='0.12.0',torch='2.9.0+cu128',cuda='12.8',capability=[8,0],use_atomic_add=False,use_fp32_reduce=True)))
    write(tmp_path/'plan.json',plan);write(tmp_path/'marlin_manifest.json',manifest)
    write(tmp_path/'summary.json',dict(status='PASS',fingerprint=plan['fingerprint'],full_model_artifact=True,completed_layers=[0,1]))
    return SimpleNamespace(root=tmp_path,path=tmp_path/'marlin_manifest.json',model=model,manifest=manifest,plan=plan)


class Wrapper:
    def __init__(self,name,cache):
        self.name=name;self.kv_cache=cache;self.device=torch.device('cpu');self.num_total_tokens=0
        self.num_captured_tokens=0;self.num_padded_tokens=0;self.captured_bsz=np.array([2]);self.calls=[]
    def register_input(self,**kwargs):self.calls.append('register')
    def __call__(self,**kwargs):self.calls.append('forward');self.num_total_tokens+=2;return self.name


def test_runner_describe_and_missing_gpu_gate_fail_closed(tmp_path):
    import subprocess,sys
    project=Path(__file__).resolve().parents[2];entry=project/'code/scripts/benchmark_aligned_w4.py'
    described=subprocess.run([sys.executable,str(entry),'--describe'],capture_output=True,text=True)
    assert described.returncode==0 and json.loads(described.stdout)['state'].startswith('description only')
    out=tmp_path/'must_not_run'
    blocked=subprocess.run([sys.executable,str(entry),'--dry-run','--manifest',str(tmp_path/'missing.json'),'--out',str(out)],capture_output=True,text=True)
    assert blocked.returncode!=0 and 'Required GPU proof not available' in blocked.stderr and not out.exists()


def test_complete_fixture_plan_builds_overlay_but_not_gpu_work(bundle,tmp_path,monkeypatch):
    import argparse,importlib.util
    from qspec.sparsespec_build import PINS
    real=Path(__file__).resolve().parents[2]
    project=tmp_path/'planning_project';project.mkdir();(project/'code').symlink_to(real/'code',target_is_directory=True)
    cache=project/'hf_cache/hub/models--Qwen--Tiny';(cache/'refs').mkdir(parents=True);(cache/'refs/main').write_text('fixture-revision')
    snapshot=cache/'snapshots/fixture-revision';snapshot.mkdir(parents=True)
    shape=dict(tiny_config(),max_position_embeddings=16384);write(snapshot/'config.json',shape)
    gate_root=tmp_path/'native_planning';gate_folder=gate_root/'capacity_kernel_gate';gate_folder.mkdir(parents=True)
    names=['scripts/benchmark_native_scaling_worker.py','qspec/native_scaling.py','third_party/SparseSpec/serve/attention/backend.py']
    cfg=dict(shape=shape,source_revisions=PINS,draft_capacity=512*1024,verify_capacity=512*1024)
    unit=dict(name='capacity_kernel_gate',mode='kernel_smoke')
    gate_plan=dict(config=cfg,units=[unit],source_hashes={n:fp((real/'code'/n).read_text()) for n in names});gate_plan['fingerprint']=fp(gate_plan)
    write(gate_root/'plan.json',gate_plan)
    write(gate_folder/'result.json',dict(status='kernel_gate_pass',unit=unit,configuration=cfg,fingerprint=gate_plan['fingerprint'],verified_query_strides=[9]))
    spec=importlib.util.spec_from_file_location('p27_planner_fixture',real/'code/scripts/benchmark_aligned_w4.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    monkeypatch.setattr(cli,'PROJECT',project);monkeypatch.setattr(cli,'manifest_revision',lambda _: 'fixture-revision')
    args=argparse.Namespace(model='Qwen/Tiny',manifest=bundle.path,native_gate=gate_folder/'result.json',batch=8,k=8,
        reserve_gib=4.,mem_fraction=.85,decode_tokens=256,warmup_tokens=32,contexts='2048')
    out=tmp_path/'planned_run';plan=cli.make_plan(args,out)
    assert len(plan['units'])==3 and {u['arm'] for u in plan['units']}=={'bf16_full','bf16_sparse','w4_sparse'}
    assert (Path(plan['config']['overlay_path'])/'serve/model/w4_draft.py').exists()
    assert cli.report(out,plan)['status']=='pending'
    u=plan['units'][0];folder=out/u['name'];folder.mkdir()
    write(folder/'result.json',dict(status='measured',unit=u,configuration=plan['config'],fingerprint=plan['fingerprint']))
    with pytest.raises(ValueError,match='isolation proof'):cli.report(out,plan)


def test_three_arm_report_and_cross_arm_target_bytes(tmp_path):
    import importlib.util
    from test_scaling_analysis import record
    real=Path(__file__).resolve().parents[2]
    spec=importlib.util.spec_from_file_location('p27_report_fixture',real/'code/scripts/benchmark_aligned_w4.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    results=[]
    for arm in ('bf16_full','bf16_sparse','w4_sparse'):
        r=record('full' if arm=='bf16_full' else 'pillar');r['unit'].update(name=arm,arm=arm)
        if arm=='w4_sparse':
            r['engine_seconds']=.05;r['milliseconds_per_engine_iteration']=5.;r['output_tokens_per_second']=14/.05
        r.update(integration_gate=dict(status='PASS'),target_weights_unchanged=True,target_weight_content_fingerprint='same',
                 role_graph_banks=dict(target=[2,18,256],draft=[2]),raw_rounds=[])
        if arm!='bf16_full':
            r['raw_rounds']=[dict(request_id=i,proposed=8,appended=[1]*7,before_output=32,after_output=39,kv_before=100,kv_after=98) for i in (0,1)]
        results.append(r)
    plan=dict(config=dict(strict_correctness='CPU canned fixture, no GPU claim'),units=[r['unit'] for r in results],scope='CPU canned report fixture');plan['fingerprint']=fp(plan)
    for r in results:
        r.update(configuration=plan['config'],fingerprint=plan['fingerprint']);folder=tmp_path/r['unit']['name'];folder.mkdir();write(folder/'result.json',r)
    report=cli.report(tmp_path,plan)
    w4=next(row for row in report['table'] if row['arm']=='w4_sparse')
    assert report['status']=='complete' and w4['versus_full']==pytest.approx(1.4) and w4['versus_bf16_sparse']==pytest.approx(1.4)
    results[-1]['target_weight_content_fingerprint']='different';write(tmp_path/'w4_sparse/result.json',results[-1])
    with pytest.raises(ValueError,match='Target bytes differ'):cli.report(tmp_path,plan)
