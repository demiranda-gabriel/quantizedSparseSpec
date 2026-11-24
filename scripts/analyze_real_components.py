"""Aggregate separate-v2 diagnostic spans by phase and median context bucket."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import atomic_json
from qspec.w4_overlay import digest


def bucket(n):return '<2k' if n<2048 else '2-4k' if n<4096 else '4-8k' if n<8192 else '8-16k' if n<16384 else '>=16k'


def analyze(root):
    result=json.loads((root/'result.json').read_text());profile=json.loads((root/'profile.json').read_text())
    if not profile['enabled']:raise ValueError('Component profiling was disabled')
    groups=defaultdict(lambda:dict(loops=0,wall_seconds=0.,components={}))
    for line in (root/'iterations.jsonl').read_text().splitlines():
        row=json.loads(line)
        for context in ('all',bucket(statistics.median(row['contexts']))):
            group=groups[(row['phase'],context)];group['loops']+=1;group['wall_seconds']+=row['wall_seconds']
            for name,metrics in row['components'].items():
                dest=group['components'].setdefault(name,dict(calls=0,host_wall_seconds=0.,cpu_process_seconds=0.,cuda_stream_seconds=0.))
                for key,value in metrics.items():dest[key]+=value
    table=[]
    for (phase,context),group in sorted(groups.items()):
        table.append(dict(phase=phase,median_context_bucket=context,loops=group['loops'],
            mean_loop_wall_ms=group['wall_seconds']/group['loops']*1000,
            components={name:dict(**m,per_loop_ms={k:1000*v/group['loops'] for k,v in m.items() if k!='calls'})
                for name,m in group['components'].items()}))
    return dict(status='diagnostic',unit=result['unit'],measurement_mode=result['measurement_mode'],table=table,
        outside_iteration=profile['outside_iteration'],interpretation=profile['interpretation'],
        limits='Component CUDA intervals are not kernel-exclusive. Enqueue idle/waits and unscoped work remain. Refill scopes include nested prefill steps; cheap capacity guards precede the original loop wall start. No causal instrumentation fraction is inferred from spans; use strict replay-matched profile-OFF instrumented/timing runs.',
        input_sha256={name:digest(root/name) for name in ('result.json','profile.json','iterations.jsonl')})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--unit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();atomic_json(a.out,analyze(a.unit))


if __name__=='__main__':main()
