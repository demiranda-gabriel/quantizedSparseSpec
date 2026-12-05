"""GPU-only one-projection reference probe; never emits a reusable Marlin gate/artifact."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.checkpoint_shards import TensorReader
from qspec.marlin_gate import TOLERANCES,sha_file,stamp,unpack_ct
from qspec.sparsespec_build import assert_compute_node,build_environment
from qspec.sparsespec_check import fingerprint


def metrics(got,reference):
    import torch
    g=got.float();r=reference.float()
    if g.shape!=r.shape or not torch.isfinite(g).all() or not torch.isfinite(r).all():raise ValueError('Invalid/nonfinite diagnostic tensors')
    d=g-r;rms=r.square().mean().sqrt().clamp_min(1e-12);tol=TOLERANCES['dense_bf16']
    scaled=d.abs()/(tol['rtol']*r.abs()+tol['atol_rms']*rms)
    worst=int(scaled.argmax());index=[worst//g.shape[-1],worst%g.shape[-1]] if g.ndim==2 else [worst]
    l2=float(d.norm()/r.norm().clamp_min(1e-12));maximum=float(scaled.max())
    return dict(relative_l2=l2,max_scaled_error=maximum,max_abs=float(d.abs().max()),reference_rms=float(rms),
        exact=torch.equal(got,reference),passes_frozen_dense_tolerance=l2<=tol['relative_l2'] and maximum<=1,
        worst_index=index,worst_got=float(g.reshape(-1)[worst]),worst_reference=float(r.reshape(-1)[worst]))


def save_diagnostic(out,report):
    if report.get('status')!='DIAGNOSTIC_ONLY_NOT_A_GATE':raise ValueError('Diagnostic cannot publish a gate result')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'diagnostic.json').exists():raise ValueError('Preserve existing diagnostic; use fresh output')
    atomic_json(out/'diagnostic.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--layer',type=int,default=1);p.add_argument('--projection',default='down_proj');p.add_argument('--rows',type=int,default=256)
    p.add_argument('--native-child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    assert_compute_node()
    if not a.native_child:
        native=PROJECT/'code/envs/sparsespec/.venv/bin/python';env=build_environment(PROJECT,PROJECT/'build_cache/sparsespec/native')
        env.update(LOCAL_RANK='0',LOCAL_WORLD_SIZE='1',PYTHONOPTIMIZE='0',VLLM_MARLIN_USE_ATOMIC_ADD='0');env.pop('VLLM_MARLIN_INPUT_DTYPE',None)
        os.execve(str(native),[str(native),str(Path(__file__).resolve()),*sys.argv[1:],'--native-child'],env)
    if (a.out/'diagnostic.json').exists():raise ValueError('Preserve existing diagnostic; use fresh output')
    plan=json.loads(a.plan.read_text());cfg=plan['config']
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt source plan')
    if a.layer not in cfg['layers'] or a.projection not in cfg['layout'] or a.rows not in cfg['rows']:raise ValueError('Probe outside source plan')
    for path,info in cfg['artifacts'].items():
        if stamp(Path(path))!=info['stamp']:raise ValueError(f'Changed source artifact:{path}')
    for name,sha in plan['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError(f'Changed source gate:{name}')
    import torch
    import vllm
    import vllm._C as binary
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.kernels.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.kernels.mixed_precision.MPLinearKernel import MPLinearLayerConfig
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new,marlin_permute_scales
    import vllm.model_executor.parameter as parameters
    if vllm.__version__!='0.12.0' or torch.cuda.get_device_capability()!=(8,0) or not __debug__:raise RuntimeError('Require gated SM80/vLLM and assertions')
    expected=next(info['sha256'] for path,info in cfg['artifacts'].items() if path.endswith('/vllm/_C.abi3.so'))
    if sha_file(Path(binary.__file__))!=expected:raise RuntimeError('Marlin binary differs')
    desc=cfg['layout'][a.projection];N,K=desc['N'],desc['K'];prefix=f'model.layers.{a.layer}.'
    with TensorReader(cfg['packed_checkpoint']) as packed,TensorReader(cfg['dense_checkpoint']) as dense:
        names=[prefix+part['name'] for part in desc['parts']]
        pq=torch.cat([packed.get_tensor(n+'.weight_packed') for n in names],0).contiguous().to('cuda')
        sc=torch.cat([packed.get_tensor(n+'.weight_scale') for n in names],0).contiguous().to('cuda')
        dw=torch.cat([dense.get_tensor(n+'.weight') for n in names],0).contiguous().to('cuda')
    empty=torch.empty(0,dtype=torch.int32,device='cuda');workspace=marlin_make_workspace_new(torch.device('cuda'))
    raw=ops.gptq_marlin_repack(pq.T.contiguous(),empty,K,N,4,False)
    scales=marlin_permute_scales(sc.T.contiguous(),K,N,128,False)
    layer=torch.nn.Module();loader=lambda *args,**kwargs:None
    with patch.object(parameters,'get_tensor_model_parallel_rank',return_value=0),patch.object(parameters,'get_tensor_model_parallel_world_size',return_value=1):
        layer.register_parameter('weight_packed',parameters.PackedvLLMParameter(data=pq.clone(),input_dim=1,output_dim=0,packed_dim=1,packed_factor=8,weight_loader=loader))
        layer.register_parameter('weight_scale',parameters.GroupQuantScaleParameter(data=sc.clone(),input_dim=1,output_dim=0,weight_loader=loader))
    config=MPLinearLayerConfig(full_weight_shape=(K,N),partition_weight_shape=(K,N),weight_type=scalar_types.uint4b8,
        act_type=torch.bfloat16,group_size=128,zero_points=False,has_g_idx=False)
    kernel=MarlinLinearKernel(config,w_q_param_name='weight_packed',w_s_param_name='weight_scale');kernel.process_weights_after_loading(layer)
    codes=torch.from_numpy(unpack_ct(pq.cpu().numpy(),K)).to('cuda',torch.float32)
    unrounded=codes*sc.float().repeat_interleave(128,dim=1)
    rebuild=unrounded.to(torch.bfloat16)
    exact=dict(dense_reconstruction=torch.equal(rebuild,dw),official_packed=torch.equal(raw,layer.weight_packed),official_scales=torch.equal(scales,layer.weight_scale))
    del codes,rebuild
    # Match the worker's FUSIONS order regardless of JSON dictionary serialization order.
    from qspec.marlin_gate import FUSIONS
    index=list(FUSIONS).index(a.projection);seed=cfg['seed']+a.layer*10000+a.rows*10+index
    generator=torch.Generator(device='cuda').manual_seed(seed)
    x=torch.randn((a.rows,K),device='cuda',dtype=torch.bfloat16,generator=generator);out=torch.empty((a.rows,N),device='cuda',dtype=torch.bfloat16)
    def call():return ops.gptq_marlin_gemm(x,out,raw,None,scales,None,None,empty,empty,empty,workspace,scalar_types.uint4b8,a.rows,N,K,True,False,True,False)
    for _ in range(3):call()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    old_reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction;old_tf32=torch.backends.cuda.matmul.allow_tf32
    cases=[]
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.inference_mode():
            for case in ('random','changed_input_graph'):
                if case=='changed_input_graph':x.copy_(torch.randn(x.shape,device='cuda',dtype=x.dtype,generator=generator))
                graph.replay();replayed=out.clone();call();eager=out.clone();official=kernel.apply_weights(layer,x)
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True;reduced=torch.mm(x,dw.T)
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;full=torch.mm(x,dw.T)
                reference=torch.mm(x.float(),dw.float().T);reference_bf16=reference.to(torch.bfloat16)
                unrounded_reference=torch.mm(x.float(),unrounded.T)
                cases.append(dict(case=case,raw_vs_default_bf16=metrics(replayed,reduced),raw_vs_full_accum_bf16=metrics(replayed,full),
                    raw_vs_fp32_rounded=metrics(replayed,reference_bf16),default_bf16_vs_fp32=metrics(reduced,reference),
                    full_accum_bf16_vs_fp32=metrics(full,reference),raw_vs_unrounded_quant_fp32=metrics(replayed,unrounded_reference.to(torch.bfloat16)),
                    reconstructed_vs_unrounded_fp32=metrics(reference,unrounded_reference),
                    raw_vs_official=metrics(replayed,official),graph_vs_eager=metrics(replayed,eager)))
        torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_reduced;torch.backends.cuda.matmul.allow_tf32=old_tf32
    save_diagnostic(a.out,dict(status='DIAGNOSTIC_ONLY_NOT_A_GATE',source_plan_fingerprint=plan['fingerprint'],
        layer=a.layer,projection=a.projection,rows=a.rows,N=N,K=K,seed=seed,exact_checks=exact,cases=cases,
        tolerance_unchanged=TOLERANCES['dense_bf16'],torch=torch.__version__,cuda=torch.version.cuda,vllm=vllm.__version__,
        marlin_binary_sha256=expected,gpu=torch.cuda.get_device_name(),fp32_reference_allow_tf32=False,
        bf16_reference_reduced_precision_modes=[True,False],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One projection/two deterministic inputs. Reference precision probe only; cannot authorize native integration or replace the failed gate.'))
    print(json.dumps(dict(status='DIAGNOSTIC_ONLY_NOT_A_GATE',out=str(a.out/'diagnostic.json'))))


if __name__=='__main__':main()
