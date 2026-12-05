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


def test_model_specific_defaults_do_not_mix_proofs_or_outputs(tmp_path):
    for kind in ('native_scaling','native_scaling_small','marlin_gate','aligned_w4'):
        assert model_output(tmp_path,kind,MODEL)!=model_output(tmp_path,kind,DEFAULT_MODEL)
        assert model_output(tmp_path,kind,MODEL).name.endswith('_8b')
    assert model_checkpoint(tmp_path,MODEL).parts[-2:]==('Qwen3-8B','gptq-w4g128')
    with pytest.raises(ValueError):model_output(tmp_path,'native','unreviewed')


@pytest.mark.parametrize('model,k,sweep',[(MODEL,4,''),(DEFAULT_MODEL,8,'8,8192')])
def test_native_cli_resolves_model_specific_default_stride_and_output(monkeypatch,model,k,sweep):
    import sys
    mod=cli('benchmark_native_scaling.py');seen={}
    def stop(args):seen.update(vars(args));raise RuntimeError('CPU planning boundary')
    monkeypatch.setattr(mod,'make_plan',stop)
    monkeypatch.setattr(sys,'argv',['benchmark_native_scaling.py','--model',model,'--dry-run'])
    with pytest.raises(RuntimeError,match='CPU planning boundary'):mod.main()
    assert seen['k']==k and seen['k_sweep_cell']==sweep and seen['out']==model_output(PROJECT,'native_scaling',model)


def test_score_tile_guard_rejects_8b_k8_but_preserves_supported_variants():
    assert score_tile_guard(config8(),[4,12])==[dict(k=4,packed_queries=20,score_tile=32),dict(k=12,packed_queries=52,score_tile=64)]
    with pytest.raises(ValueError,match='packed_Q=36'):score_tile_guard(config8(),[8])
    small=dict(config8(),num_attention_heads=16)
    assert len(score_tile_guard(small,[4,8,12]))==3


def test_8b_memory_includes_actual_target_packed_draft_metadata_and_growth():
    c=memory_components(config8(),8,4)
    assert c['target_bytes']==16_381_470_720
    assert c['kv_bytes_per_token']==147456 and c['metadata_bytes']==2_717_908_992
    assert c['merge_extra_bytes']==402653184
    assert 4*1024**3<c['minimum_reserve_bytes']<5*1024**3
    fits={(b,L):memory_cell(config8(),b,L) for b in (8,16,32) for L in (2048,4096,8192,16384)}
    assert {key for key,r in fits.items() if r['aligned_planning_fit']}=={(8,2048),(8,4096),(16,2048)}
    assert fits[8,8192]['native_planning_fit'] and not fits[8,8192]['aligned_planning_fit']
    assert not fits[32,16384]['index_fits']
    assert not memory_cell(config8(),8,4096,reserve_bytes=4*1024**3)['aligned_planning_fit']
    assert memory_cell(config8(),8,8192,total_bytes=40*1024**3)['aligned_planning_fit']


def test_sharded_reader_matches_single_file_without_loading_full_model(tmp_path):
    a=torch.arange(12,dtype=torch.float32).reshape(3,4).to(torch.bfloat16);b=torch.ones(8,dtype=torch.int32)
    save_file({'a':a},str(tmp_path/'one.safetensors'));save_file({'b':b},str(tmp_path/'two.safetensors'))
    write(tmp_path/'model.safetensors.index.json',dict(weight_map={'a':'one.safetensors','b':'two.safetensors'}))
    inv,headers=inventory(tmp_path)
    assert set(headers)=={'a','b'} and len(inv['files'])==3
    with TensorReader(inv) as reader:
        assert torch.equal(reader.get_tensor('a'),a) and torch.equal(reader.get_tensor('b'),b)
    single=tmp_path/'single';single.mkdir();save_file({'a':a,'b':b},str(single/'model.safetensors'))
    single_headers=inventory(single)[1]
    assert {n:(v['dtype'],v['shape']) for n,v in single_headers.items()}=={n:(v['dtype'],v['shape']) for n,v in headers.items()}


@pytest.mark.parametrize('kind',['wrong_map','duplicate','missing','escape'])
def test_shard_inventory_rejects_inconsistent_or_unsafe_index(tmp_path,kind):
    save_file({'a':torch.ones(2)},str(tmp_path/'one.safetensors'))
    save_file({'a' if kind=='duplicate' else 'b':torch.ones(2)},str(tmp_path/'two.safetensors'))
    mapping={'a':'one.safetensors','b':'two.safetensors'}
    if kind=='wrong_map':mapping={'a':'two.safetensors','b':'one.safetensors'}
    if kind=='missing':mapping['b']='missing.safetensors'
    if kind=='escape':mapping['a']='../one.safetensors'
    write(tmp_path/'model.safetensors.index.json',dict(weight_map=mapping))
    with pytest.raises(ValueError):inventory(tmp_path)


