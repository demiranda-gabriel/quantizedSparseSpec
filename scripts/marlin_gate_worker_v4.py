"""P2.5 allocated-A100 layer repack/reference gate and projection-only microbench."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.marlin_gate import FUSIONS,inverse_scales,passes,sha_file,stamp,unpack_ct,unpack_marlin
from qspec.checkpoint_shards import TensorReader
from qspec.marlin_reference_v4 import POLICY,REFERENCE_KEY,authoritative_reference,validate_config,validate_layer
from qspec.sparsespec_build import assert_compute_node,assert_cuda_major
from qspec.sparsespec_check import fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--layer',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_compute_node();plan=json.loads(a.plan.read_text());cfg=plan['config']
    if fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:raise ValueError('Corrupt plan')
    validate_config(cfg)
    if a.layer not in cfg['layers']:raise ValueError('Unplanned layer')
    for name,sha in plan['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError(f'Changed gate source:{name}')
    for path,info in cfg['artifacts'].items():
        if stamp(Path(path))!=info['stamp']:raise ValueError(f'Changed source artifact:{path}')
    import numpy as np
    import torch
    import vllm
    import vllm._C as marlin_binary
    from safetensors.torch import save_file
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.kernels.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.kernels.mixed_precision.MPLinearKernel import MPLinearLayerConfig
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new,marlin_permute_scales
    import vllm.model_executor.parameter as parameters
    assert_cuda_major(torch.version.cuda,Path(os.environ['CUDA_HOME']))
    if not __debug__ or vllm.__version__!='0.12.0' or not torch.cuda.is_available():raise RuntimeError('Require vLLM0.12 CUDA and assertions')
    if torch.cuda.get_device_capability()!=(8,0) or 'A100' not in torch.cuda.get_device_name():raise RuntimeError('Require allocated A100 SM80')
    expected=PROJECT/'code/envs/sparsespec/.venv/lib/python3.12/site-packages/vllm'
    if Path(vllm.__file__).resolve().parent!=expected.resolve():raise RuntimeError('Wrong vLLM implementation')
    if Path(marlin_binary.__file__).resolve()!=(expected/'_C.abi3.so').resolve():raise RuntimeError('Wrong loaded Marlin binary')
    if os.environ.get('VLLM_MARLIN_INPUT_DTYPE'):raise RuntimeError('Activation quantization override forbidden')
    a.out.mkdir(parents=True,exist_ok=True)
    prefix=f'model.layers.{a.layer}.';contexts={};checks=[];timings=[]
    def compare(got,ref,tolerance,enforce=True):
        d=got.float()-ref.float();r=ref.float();rms=r.square().mean().sqrt().clamp_min(1e-12)
        scaled=d.abs()/(tolerance['rtol']*r.abs()+tolerance['atol_rms']*rms)
        metrics=dict(relative_l2=float(d.norm()/r.norm().clamp_min(1e-12)),max_scaled_error=float(scaled.max()),
                     max_abs=float(d.abs().max()),reference_rms=float(rms))
        if enforce and not passes(metrics,tolerance):raise AssertionError(f'Predeclared numeric gate failed:{metrics}/{tolerance}')
        return metrics
    def official(packed,scales,N,K):
        layer=torch.nn.Module();loader=lambda *args,**kwargs:None
        # TP1 metadata construction only, not a distributed vLLM engine or a kernel modification.
        with patch.object(parameters,'get_tensor_model_parallel_rank',return_value=0),patch.object(parameters,'get_tensor_model_parallel_world_size',return_value=1):
            layer.register_parameter('weight_packed',parameters.PackedvLLMParameter(data=packed.clone(),input_dim=1,output_dim=0,packed_dim=1,packed_factor=8,weight_loader=loader))
            layer.register_parameter('weight_scale',parameters.GroupQuantScaleParameter(data=scales.clone(),input_dim=1,output_dim=0,weight_loader=loader))
        c=MPLinearLayerConfig(full_weight_shape=(K,N),partition_weight_shape=(K,N),weight_type=scalar_types.uint4b8,
                              act_type=torch.bfloat16,group_size=128,zero_points=False,has_g_idx=False)
        ok,why=MarlinLinearKernel.can_implement(c)
        if not ok:raise RuntimeError(why)
        kernel=MarlinLinearKernel(c,w_q_param_name='weight_packed',w_s_param_name='weight_scale')
        kernel.process_weights_after_loading(layer)
        return layer,kernel
    empty=torch.empty(0,dtype=torch.int32,device='cuda')
    with torch.inference_mode(),TensorReader(cfg['packed_checkpoint']) as packed_file,TensorReader(cfg['dense_checkpoint']) as dense_file:
        for name in FUSIONS:
            desc=cfg['layout'][name]
            N,K=desc['N'],desc['K'];packed=[];scales=[];dense=[];slices=[];offset=0
            for part in desc['parts']:
                base=prefix+part['name'];pq=packed_file.get_tensor(base+'.weight_packed');ps=packed_file.get_tensor(base+'.weight_scale')
                if packed_file.get_tensor(base+'.weight_shape').tolist()!=[part['N'],K]:raise ValueError('Stored logical weight_shape mismatch')
                packed.append(pq);scales.append(ps);dense.append(dense_file.get_tensor(base+'.weight'))
                slices.append(dict(source=base,start=offset,stop=offset+part['N']));offset+=part['N']
            pq=torch.cat(packed,0).contiguous();sc=torch.cat(scales,0).contiguous();dw=torch.cat(dense,0).to('cuda')
            codes=unpack_ct(pq.numpy(),K)
            sc_gpu=sc.to('cuda');code_gpu=torch.from_numpy(codes).to(device='cuda',dtype=torch.float32)
            rebuilt=(code_gpu*sc_gpu.float().repeat_interleave(128,dim=1)).to(torch.bfloat16)
            if not torch.equal(rebuilt,dw):raise AssertionError('Packed codes/scales do not exactly reconstruct dense_bf16 weights')
            del code_gpu,rebuilt
            pq_gpu=pq.to('cuda');ref_layer,ref_kernel=official(pq_gpu,sc_gpu,N,K)
            # Fused CT rows are formed before the opaque Marlin permutation. No concatenation of
            # separately Marlin-permuted Q/K/V or gate/up byte arrays occurs here.
            raw=ops.gptq_marlin_repack(pq_gpu.T.contiguous(),empty,K,N,4,False)
            raw_scales=marlin_permute_scales(sc_gpu.T.contiguous(),K,N,128,False)
            if not torch.equal(raw,ref_layer.weight_packed) or not torch.equal(raw_scales,ref_layer.weight_scale):
                raise AssertionError('Low-level repack differs from official MarlinLinearKernel transformation')
            if not np.array_equal(unpack_marlin(raw.cpu().numpy(),N,K),codes):raise AssertionError('Independent Marlin code round trip failed')
            if not np.array_equal(inverse_scales(raw_scales.float().cpu().numpy(),N,K),sc.float().numpy()):
                raise AssertionError('Independent scale inverse failed')
            contexts[name]=dict(N=N,K=K,packed=raw,scales=raw_scales,dense=dw,workspace=marlin_make_workspace_new(torch.device('cuda')),
                                official_layer=ref_layer,official_kernel=ref_kernel)
            checks.append(dict(projection=name,N=N,K=K,slices=slices,dense_weight_exact=True,official_packed_exact=True,
                               code_round_trip_exact=True,scale_inverse_exact=True,output_checks=[]))
        eviction=torch.zeros(cfg['eviction_bytes'],dtype=torch.uint8,device='cuda')
        side=torch.cuda.Stream();torch.cuda.synchronize()
        def raw_call(c,x,out):
            return ops.gptq_marlin_gemm(x,out,c['packed'],None,c['scales'],None,None,empty,empty,empty,c['workspace'],
                scalar_types.uint4b8,x.shape[0],c['N'],c['K'],True,False,True,False)
        def sample_ms(fn,repeat,evict=False):
            if evict:eviction.add_(1)
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):fn()
            end.record();end.synchronize();return start.elapsed_time(end)/repeat
        def summarize(values):
            return dict(n=len(values),median_ms=float(np.median(values)),p10_ms=float(np.quantile(values,.1)),p90_ms=float(np.quantile(values,.9)))
        def measure_pair(w4,bf16,label,M):
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(cfg['warmup']):w4();bf16()
            torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
            graphs={}
            for arm,fn in (('w4',w4),('bf16',bf16)):
                for repeats in (1,cfg['repeats']):
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=side):
                        for _ in range(repeats):fn()
                    graphs[arm,repeats]=graph
            modes={}
            for mode in ('eager_warm','graph_warm','graph_l2_pressure'):
                values={'w4':[],'bf16':[]}
                for index in range(cfg['samples']):
                    for arm in (('w4','bf16') if index%2==0 else ('bf16','w4')):
                        fn=w4 if arm=='w4' else bf16
                        if mode=='eager_warm':value=sample_ms(fn,cfg['repeats'])
                        elif mode=='graph_warm':value=sample_ms(graphs[arm,cfg['repeats']].replay,1)/cfg['repeats']
                        else:value=sample_ms(graphs[arm,1].replay,1,True)
                        values[arm].append(value)
                modes[mode]={arm:summarize(vals) for arm,vals in values.items()}
                modes[mode]['bf16_over_w4']=modes[mode]['bf16']['median_ms']/modes[mode]['w4']['median_ms']
            timings.append(dict(projection=label,rows=M,modes=modes))
            return graphs
        def numeric_suite(name,c,M,seed,timed=False):
            index=list(FUSIONS).index(name)
            gen=torch.Generator(device='cuda').manual_seed(seed+a.layer*10000+M*10+index)
            x=torch.randn((M,c['K']),device='cuda',dtype=torch.bfloat16,generator=gen)
            out=torch.empty((M,c['N']),device='cuda',dtype=torch.bfloat16);dense_out=torch.empty_like(out)
            w4=lambda c=c,x=x,out=out:raw_call(c,x,out)
            bf16=lambda c=c,x=x,out=dense_out:torch.mm(x,c['dense'].T,out=out)
            check=next(r for r in checks if r['projection']==name)
            def check_output(case,graph_equal=None):
                result=w4() if case=='random' else out
                if result.data_ptr()!=out.data_ptr():raise AssertionError('Persistent Marlin output buffer not honored')
                official=c['official_kernel'].apply_weights(c['official_layer'],x)
                if not torch.equal(out,official):raise AssertionError('v4 output differs bitwise from official Marlin')
                bf16()
                old=compare(out,dense_out,cfg['tolerances'][REFERENCE_KEY],enforce=False)
                gold=authoritative_reference(x,c['dense'])
                check['output_checks'].append(dict(rows=M,seed=seed,case=case,
                    fp32_bf16_reference=compare(out,gold,cfg['tolerances'][REFERENCE_KEY]),
                    official_marlin=compare(out,official,cfg['tolerances']['official_marlin']),
                    official_bitwise=True,graph_eager_bitwise=graph_equal,
                    legacy_default_bf16_diagnostic=old))
            check_output('random')
            if timed:graphs=measure_pair(w4,bf16,name,M);graph=graphs['w4',1]
            else:
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(cfg['warmup']):w4()
                torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=side):w4()
                graphs=None
            x.copy_(torch.randn(x.shape,device='cuda',dtype=torch.bfloat16,generator=gen))
            graph.replay();replay=out.clone();w4()
            if not torch.equal(replay,out):raise AssertionError('v4 changed-input graph differs bitwise from eager')
            check_output('changed_input_graph',True)
            del graph,graphs
            return (w4,bf16,(x,out,dense_out)) if timed else None
        for M in cfg['rows']:
            calls={};buffers={}
            for name,c in contexts.items():
                print(json.dumps(dict(layer=a.layer,projection=name,rows=M,stage='v4_fp32_reference_gate')),flush=True)
                w4,bf16,buffer=numeric_suite(name,c,M,cfg['seed'],True)
                calls[name]=(w4,bf16);buffers[name]=buffer
                for seed in cfg['numerical_seeds']:numeric_suite(name,c,M,seed)
            def sequence(arm):
                for name in FUSIONS:calls[name][arm]()
            graphs=measure_pair(lambda:sequence(0),lambda:sequence(1),'four_projection_sequence',M)
            del graphs,calls,buffers
        for reg in cfg['regression_cases']:
            if reg['layer']==a.layer and (reg['rows'] not in cfg['rows'] or reg['seed'] not in (cfg['seed'],*cfg['numerical_seeds'])):
                numeric_suite(reg['projection'],contexts[reg['projection']],reg['rows'],reg['seed'])
        tensors={}
        for name,c in contexts.items():
            tensors[name+'.weight_packed']=c['packed'].detach().cpu().contiguous()
            tensors[name+'.weight_scale']=c['scales'].detach().cpu().contiguous()
        target=a.out/'marlin_weights.safetensors';temporary=a.out/'marlin_weights.safetensors.tmp'
        save_file(tensors,str(temporary),metadata=dict(layout='vllm0.12.Marlin.W4A16.uint4b8.g128.TP1',layer=str(a.layer),plan_fingerprint=plan['fingerprint']))
        os.replace(temporary,target)
        result=dict(gate='PASS',layer=a.layer,fingerprint=plan['fingerprint'],configuration=cfg,checks=checks,timings=timings,
                    artifact=dict(path=str(target),sha256=sha_file(target),bytes=target.stat().st_size),
                    runtime=dict(torch=torch.__version__,vllm=vllm.__version__,vllm_module=vllm.__file__,cuda=torch.version.cuda,
                                 marlin_binary=marlin_binary.__file__,use_atomic_add=False,use_fp32_reduce=True,
                                 gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                                 bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                                 peak_cuda_bytes=torch.cuda.max_memory_allocated()),
                    scope='Projection GEMMs only, reconstructed W4 BF16 baseline, no model/cache/attention/engine integration or correctness PASS.')
        result.update(proof_version=4,reference_policy=POLICY)
        validate_layer(result,cfg)
        atomic_json(a.out/'result.json',result)


if __name__=='__main__':main()
