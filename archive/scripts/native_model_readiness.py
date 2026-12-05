"""P2.8 CPU/header-only model compatibility and analytic 40 GB memory inventory."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec.native_models import SUPPORTED_MODELS,audit_native_checkpoint,cached_config,memory_cell,score_tile_guard
from qspec.runio import manifest_revision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=SUPPORTED_MODELS,default='Qwen/Qwen3-8B');p.add_argument('--k',type=int,default=4)
    p.add_argument('--gpu-bytes',type=int,default=40_000_000_000)
    p.add_argument('--mem-fraction',type=float,default=.85);p.add_argument('--reserve-gib',type=float,default=5.)
    p.add_argument('--out',type=Path);a=p.parse_args()
    if a.gpu_bytes<=0 or not 0<a.mem_fraction<1 or a.reserve_gib<=0 or a.k not in (4,8,12):p.error('Invalid memory/stride settings')
    revision=manifest_revision(a.model);cfg=cached_config(PROJECT,a.model,revision)
    gate=audit_native_checkpoint(PROJECT,a.model,revision,cfg)
    result=dict(model=a.model,revision=revision,config=cfg,header_audit=gate,
        score_tiles=score_tile_guard(cfg,[a.k]),gpu_total_bytes=a.gpu_bytes,mem_fraction=a.mem_fraction,
        reserve_bytes=int(a.reserve_gib*1024**3),
        cells=[memory_cell(cfg,b,L,a.k,a.gpu_bytes,a.mem_fraction,int(a.reserve_gib*1024**3)) for b in (8,16,32) for L in (2048,4096,8192,16384)],
        scope='Analytic admission/resource guards only; not measured CUDA allocation, graph fit, speed or exactness. No weights loaded.')
    if a.out:atomic_json(a.out,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
