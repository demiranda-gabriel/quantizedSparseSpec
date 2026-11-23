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


def test_full_manifest_and_memory_budget(bundle):
    proof=load_manifest(bundle.path,bundle.model.config,(2,));assert len(proof.layer_paths)==2
    assert proof.source_revision=='unknown' and proof.packed_bytes>0
    a=reserve_w4_resources(bundle.path,bundle.model.config,2,8,'w4')
    b=reserve_w4_resources(bundle.path,bundle.model.config,2,8,'bf16_control')
    assert a.reserved_model_bytes==b.reserved_model_bytes==a.target_bytes+a.packed_bytes+a.reserve_bytes
    with pytest.raises(ValueError,match='minimum'):reserve_w4_resources(bundle.path,bundle.model.config,2,8,reserve_bytes=1)


def test_partial_manifest_and_ungated_rows_reject(bundle):
    m=copy.deepcopy(bundle.manifest);m['full_model_artifact']=False;write(bundle.path,m)
    with pytest.raises(ValueError,match='full-model'):load_manifest(bundle.path,bundle.model.config,(2,))
    write(bundle.path,bundle.manifest)
    with pytest.raises(ValueError,match='row count'):load_manifest(bundle.path,bundle.model.config,(16,))


def test_corrupt_artifact_and_missing_graph_proof_reject(bundle):
    path=bundle.root/'layer_000/result.json';r=json.loads(path.read_text());r['checks'][0]['output_checks']=[c for c in r['checks'][0]['output_checks'] if c['case']!='changed_input_graph'];write(path,r)
    with pytest.raises(ValueError,match='graph check'):load_manifest(bundle.path,bundle.model.config,(2,))
    r['checks'][0]['output_checks']=[];write(path,r)
    artifact=bundle.root/'layer_000/marlin_weights.safetensors'
    with artifact.open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='changed'):load_manifest(bundle.path,bundle.model.config,(2,))


def test_changed_tolerance_provenance_or_runtime_reject(bundle):
    rpath=bundle.root/'layer_000/result.json';r=json.loads(rpath.read_text());r['runtime']['use_atomic_add']=True;write(rpath,r)
    with pytest.raises(ValueError,match='execution proof'):load_manifest(bundle.path,bundle.model.config,(2,))
    plan=copy.deepcopy(bundle.plan);plan['config']['tolerances']['dense_bf16']['relative_l2']=1.
    plan['fingerprint']=fp({k:v for k,v in plan.items() if k!='fingerprint'});write(bundle.root/'plan.json',plan)
    m=copy.deepcopy(bundle.manifest);m['plan_fingerprint']=plan['fingerprint'];write(bundle.path,m)
    summary=json.loads((bundle.root/'summary.json').read_text());summary['fingerprint']=plan['fingerprint'];write(bundle.root/'summary.json',summary)
    with pytest.raises(ValueError,match='tolerances'):load_manifest(bundle.path,bundle.model.config,(2,))


def test_view_with_reference_dequant_keeps_target_and_aliases(bundle):
    from safetensors import safe_open
    proof=load_manifest(bundle.path,bundle.model.config,(2,));before=target_snapshot(bundle.model)
    backend=ReferenceDequantBackend(decode)
    def factory(i,name,old):
        with safe_open(str(proof.layer_paths[i]),framework='pt',device='cpu') as f:
            return PackedDraftLinear(f.get_tensor(name+'.weight_packed'),f.get_tensor(name+'.weight_scale'),old.out_features,old.in_features,(2,),backend)
    view=build_detached_view(bundle.model,factory)
    assert view.embed_tokens is bundle.model.embed_tokens and view.norm is bundle.model.norm
    assert view.lm_head.weight is bundle.model.embed_tokens.weight
    assert view.kv_cache is bundle.model.kv_cache
    with torch.inference_mode():
        ids=torch.tensor([1,2]);original=bundle.model(ids).clone();draft=view(ids).clone()
    assert not torch.equal(original,draft)
    assert_target_unchanged(bundle.model,before)
    assert all(isinstance(b.self_attn.wqkv,torch.nn.Linear) for b in bundle.model.layers)
    assert all(isinstance(b.self_attn.wqkv,PackedDraftLinear) for b in view.layers)


def test_bf16_no_quant_detached_view_is_bitwise_control(bundle):
    before=target_snapshot(bundle.model);view=build_detached_view(bundle.model,lambda i,name,old:old)
    with torch.inference_mode():
        for ids in (torch.tensor([1,2]),torch.tensor([3,4])):assert torch.equal(bundle.model(ids),view(ids))
    assert_target_unchanged(bundle.model,before)


def test_factory_mutating_target_bytes_fails_closed(bundle):
    def bad(i,name,old):
        with torch.no_grad():old.weight.add_(1)
        return old
    with pytest.raises(RuntimeError,match='target'):build_detached_view(bundle.model,bad)


class Wrapper:
    def __init__(self,name,cache):
        self.name=name;self.kv_cache=cache;self.device=torch.device('cpu');self.num_total_tokens=0
        self.num_captured_tokens=0;self.num_padded_tokens=0;self.captured_bsz=np.array([2]);self.calls=[]
    def register_input(self,**kwargs):self.calls.append('register')
    def __call__(self,**kwargs):self.calls.append('forward');self.num_total_tokens+=2;return self.name


def test_role_dispatch_mixed_and_stale_roles_fail_closed():
    cache=SimpleNamespace(phase=0);t=Wrapper('BF16',cache);d=Wrapper('W4',cache);r=AlignedWeightRoleDispatcher(t,d)
    for roles in (['DRAFT','VERIFY'],['DRAFT','NORMAL'],['STALL'],['unknown']):
        with pytest.raises(ValueError):r.set_request_roles(roles)
    with pytest.raises(RuntimeError):r()
    for roles,expected in ((['NORMAL','VERIFY'],'BF16'),(['DRAFT','STALL'],'W4'),(['VERIFY'],'BF16')):
        r.set_request_roles(roles);r.register_input()
        with pytest.raises(RuntimeError):r.set_request_roles(['DRAFT'])
        assert r()==expected
    assert r.num_total_tokens==6 and r.kv_cache is cache


def test_packed_linear_rejects_ungated_rows_and_dtypes(bundle):
    proof=load_manifest(bundle.path,bundle.model.config,(2,))
    from safetensors import safe_open
    with safe_open(str(proof.layer_paths[0]),framework='pt',device='cpu') as f:
        p=f.get_tensor('o_proj.weight_packed');s=f.get_tensor('o_proj.weight_scale')
    layer=PackedDraftLinear(p,s,128,128,(2,),ReferenceDequantBackend(decode))
    with torch.inference_mode():
        with pytest.raises(ValueError,match='shape'):layer(torch.randn(3,128,dtype=torch.bfloat16))
        with pytest.raises(ValueError,match='BF16'):layer(torch.randn(2,128))


def test_real_patch_and_overlay_are_tested_source(tmp_path):
    project=Path(__file__).resolve().parents[2]
    patch=project/'code/third_party_patches/sparsespec_aligned_w4_impl.patch'
    assert patch.read_text()==implementation_patch(project)
    before=sha(project/'code/third_party/SparseSpec/serve/run.py')
    overlay,info=materialize_overlay(project,tmp_path/'overlay_run')
    assert (overlay/'serve/model/w4_draft.py').read_text()==(project/'code/qspec/w4_draft.py').read_text()
    assert sha(project/'code/third_party/SparseSpec/serve/run.py')==before
    assert materialize_overlay(project,tmp_path/'overlay_run')[1]==info
    with (overlay/'serve/model/w4_draft.py').open('a') as f:f.write('\n#modified\n')
    with pytest.raises(ValueError,match='changed'):materialize_overlay(project,tmp_path/'overlay_run')


def test_wrong_fusion_order_rejects_even_if_geometry_matches(bundle):
    plan=copy.deepcopy(bundle.plan)
    plan['config']['layout']['wqkv']['parts'][0],plan['config']['layout']['wqkv']['parts'][1]=plan['config']['layout']['wqkv']['parts'][1],plan['config']['layout']['wqkv']['parts'][0]
    plan['fingerprint']=fp({k:v for k,v in plan.items() if k!='fingerprint'});write(bundle.root/'plan.json',plan)
    m=copy.deepcopy(bundle.manifest);m['plan_fingerprint']=plan['fingerprint'];m['fusion_layout']=plan['config']['layout'];write(bundle.path,m)
    s=json.loads((bundle.root/'summary.json').read_text());s['fingerprint']=plan['fingerprint'];write(bundle.root/'summary.json',s)
    with pytest.raises(ValueError,match='fusion order'):load_manifest(bundle.path,bundle.model.config,(2,))


def test_matched_units_and_raw_round_window_boundaries():
    from qspec.w4_runplan import matched_units,select_window_rounds
    units=matched_units(8,[2048,8192],8)
    assert len(units)==6 and {u['arm'] for u in units}=={'bf16_full','bf16_sparse','w4_sparse'}
    assert len({u['seed'] for u in units[:3]})==1 and all(u['scheduler']=='naive' for u in units)
    with pytest.raises(ValueError):matched_units(1,[2048],8)
    def event(i,before,after):return dict(request_id=i,before_output=before,after_output=after,appended=[1]*(after-before))
    events=[event(0,1,8),event(0,8,15),event(1,10,17),event(0,15,22),event(0,22,29)]
    selected=select_window_rounds(events,[8,10],[22,17])
    assert selected==events[1:4] and sum(len(e['appended']) for e in selected)==21
    with pytest.raises(ValueError):select_window_rounds([event(3,1,2)],[1,1],[2,2])


def test_native_proof_source_and_stride_rejections(tmp_path):
    from qspec.w4_runplan import native_gate
    from qspec.sparsespec_build import PINS
    project=tmp_path/'project';hashes={}
    names=['scripts/benchmark_native_scaling_worker.py','qspec/native_scaling.py','third_party/SparseSpec/serve/attention/backend.py']
    for name in names:
        path=project/'code'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# CPU fixture\n');hashes[name]=fp(path.read_text())
    root=tmp_path/'native';folder=root/'capacity_kernel_gate';folder.mkdir(parents=True)
    cfg=dict(shape=tiny_config(),source_revisions=PINS,draft_capacity=512*1024,verify_capacity=512*1024)
    unit=dict(name='capacity_kernel_gate',mode='kernel_smoke');plan=dict(config=cfg,units=[unit],source_hashes=hashes);plan['fingerprint']=fp(plan)
    r=dict(unit=unit,status='kernel_gate_pass',configuration=cfg,fingerprint=plan['fingerprint'],verified_query_strides=[9])
    write(root/'plan.json',plan);write(folder/'result.json',r)
    assert native_gate(folder/'result.json',tiny_config(),8,project)['fingerprint']==plan['fingerprint']
    with pytest.raises(ValueError,match='stride'):native_gate(folder/'result.json',tiny_config(),12,project)
    (project/'code'/names[0]).write_text('# changed\n')
    with pytest.raises(ValueError,match='source changed'):native_gate(folder/'result.json',tiny_config(),8,project)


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
