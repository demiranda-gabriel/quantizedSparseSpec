"""P2.8 CPU tests: model isolation, 8B admission, shards and source tile guards."""
import argparse
import copy
import importlib.util
import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from qspec.checkpoint_shards import TensorReader,inventory
from qspec.marlin_gate import shapes
from qspec.native_models import (DEFAULT_MODEL,SHAPE_KEYS,cached_config,memory_cell,memory_components,
                                 model_checkpoint,model_output,score_tile_guard)

PROJECT=Path(__file__).resolve().parents[2]
MODEL='Qwen/Qwen3-8B'
REV='b968826d9c46dd6066d109eabc6255188de91218'


def config8():return cached_config(PROJECT,MODEL,REV)
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
def cli(name):
    spec=importlib.util.spec_from_file_location('p28_'+name,PROJECT/'code/scripts'/name)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def header_file(path,entries):
    # Header-only planning fixture, deliberately not a loadable GPU artifact.
    raw=json.dumps(entries).encode();path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(struct.pack('<Q',len(raw))+raw)


def test_aligned_describe_uses_8b_proofs_reserve_and_stride(monkeypatch,capsys):
    import sys
    mod=cli('benchmark_aligned_w4.py')
    monkeypatch.setattr(sys,'argv',['benchmark_aligned_w4.py','--model',MODEL,'--describe']);mod.main()
    description=json.loads(capsys.readouterr().out)
    assert description['k']==4 and description['reserve_gib']==5.
    assert '/marlin_gate_8b/' in description['required_full_marlin_gate']
    assert '/native_scaling_small_8b/' in description['required_native_kernel_gate']


def test_marlin_cli_resolves_8b_checkpoint_before_planning(monkeypatch,tmp_path):
    import sys
    mod=cli('check_marlin_draft.py');seen={}
    def stop(args,out):seen.update(vars(args));raise RuntimeError('CPU planning boundary')
    monkeypatch.setattr(mod,'make_plan',stop)
    monkeypatch.setattr(sys,'argv',['check_marlin_draft.py','--model',MODEL,'--out',str(tmp_path/'new_gate'),'--dry-run'])
    with pytest.raises(RuntimeError,match='CPU planning boundary'):mod.main()
    assert seen['checkpoint']==model_checkpoint(PROJECT,MODEL)


def test_native_and_aligned_plans_reject_8b_k8_before_any_gpu_work():
    native=cli('benchmark_native_scaling.py')
    args=argparse.Namespace(model=MODEL,batches='8',contexts='4096',schedulers='naive',k=4,index_capacity='512k',
        mem_fraction=.85,decode_tokens=256,warmup_tokens=32,k_sweep_cell='')
    plan=native.make_plan(args)
    assert plan['config']['model_revision']==REV and plan['config']['shape']['num_hidden_layers']==36
    assert plan['config']['kernel_reference_strides']==[5] and len(plan['units'])==3
    args.k=8
    with pytest.raises(ValueError,match='score tile'):native.make_plan(args)
    args.k=4;args.k_sweep_cell='8,4096'
    with pytest.raises(ValueError,match='score tile'):native.make_plan(args)
    aligned=cli('benchmark_aligned_w4.py');args.k=8
    with pytest.raises(ValueError,match='score tile'):aligned.make_plan(args,Path('/unused'))


def test_marlin_8b_sharded_plan_and_model_mismatch(tmp_path,monkeypatch):
    mod=cli('check_marlin_draft.py');cfg=config8()
    # Retain real pinned geometry, but only fake shard headers and hashes, never 8B tensors.
    from test_marlin_gate import config as quant_config
    cfg['quantization_config']=quant_config()['quantization_config']
    root=tmp_path/'8b';write(root/'packed/config.json',cfg)
    write(root/'config_qspec.json',dict(model=MODEL,model_revision=REV,num_bits=4,group_size=128,symmetric=True))
    packed={};dense={}
    for layer in range(36):
        for group in shapes(cfg).values():
            for part in group['parts']:
                n=f'model.layers.{layer}.'+part['name'];N,K=part['N'],part['K']
                packed[n+'.weight_packed']=dict(dtype='I32',shape=[N,K//8])
                packed[n+'.weight_scale']=dict(dtype='BF16',shape=[N,K//128])
                packed[n+'.weight_shape']=dict(dtype='I64',shape=[2])
                dense[n+'.weight']=dict(dtype='BF16',shape=[N,K])
    for directory,entries in ((root/'packed',packed),(root/'dense_bf16',dense)):
        keys=list(entries);halves=(keys[::2],keys[1::2]);mapping={}
        for j,keys in enumerate(halves):
            shard=f'fixture-{j}.safetensors';header_file(directory/shard,{n:entries[n] for n in keys});mapping.update({n:shard for n in keys})
        write(directory/'model.safetensors.index.json',dict(weight_map=mapping))
    dense_cfg={k:v for k,v in cfg.items() if k!='quantization_config'}
    write(root/'dense_bf16/config.json',dense_cfg)
    good_report=dict(bits=4,group=128,layers_checked=252,max_distinct=16,ok=True,embed_unchanged=True,lm_head_unchanged=True)
    write(root/'dense_bf16/densify_report.json',good_report);(root/'dense_bf16/DONE').write_text('CPU fixture only\n')
    monkeypatch.setattr(mod,'sha_file',lambda _: 'CPU_fixture_only_not_a_GPU_proof')
    out=tmp_path/'gate';out.mkdir();args=argparse.Namespace(checkpoint=root,model=MODEL,layers='all',rows='8,16,32,64,128,256,640',repeats=20,samples=20)
    plan=mod.make_plan(args,out)
    assert plan['config']['total_model_layers']==36 and plan['config']['rows']==[8,16,32,64,128,256,640]
    assert len(plan['config']['packed_checkpoint']['files'])==3 and len(plan['config']['dense_checkpoint']['files'])==3
    assert str(root/'dense_bf16/densify_report.json') in plan['config']['artifacts']
    # Even a plain tensor fixture in dense/ cannot replace the explicitly validated export.
    (root/'dense_bf16').rename(root/'dense')
    with pytest.raises(ValueError,match='Completed dense_bf16'):mod.make_plan(args,out)
    (root/'dense').rename(root/'dense_bf16');(root/'dense_bf16/DONE').unlink()
    with pytest.raises(ValueError,match='Completed dense_bf16'):mod.make_plan(args,out)
    (root/'dense_bf16/DONE').write_text('CPU fixture only\n')
    write(root/'dense_bf16/densify_report.json',dict(good_report,ok=False))
    with pytest.raises(ValueError,match='export validation'):mod.make_plan(args,out)
    write(root/'dense_bf16/densify_report.json',good_report)
    write(root/'dense_bf16/config.json',cfg)
    with pytest.raises(ValueError,match='config is quantized'):mod.make_plan(args,out)
    write(root/'dense_bf16/config.json',dense_cfg)
    args.model=DEFAULT_MODEL
    with pytest.raises(ValueError,match='geometry'):mod.make_plan(args,out)
    args.model=MODEL
    write(root/'config_qspec.json',dict(model=DEFAULT_MODEL,model_revision='unknown'))
    with pytest.raises(ValueError,match='model/revision'):mod.make_plan(args,out)
