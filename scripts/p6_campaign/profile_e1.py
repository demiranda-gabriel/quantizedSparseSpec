"""E1d: where the round time goes at batch 32, cap 1,024 (component profile runs; not timing claims)."""
import json
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
out = {}
for tag, unit in (('e1_profile_b32_c1024_r1_base', 'b32_bf16_full'), ('e1_profile_b32_c1024_r1_full4', 'b32_w4_full')):
    phases = defaultdict(lambda: dict(n=0, wall=0., comp=defaultdict(lambda: [0., 0.])))
    for line in (ROOT / tag / unit / 'iterations.jsonl').open():
        row = json.loads(line)
        p = phases[row['phase']]
        p['n'] += 1
        p['wall'] += row['wall_seconds']
        for name, m in row.get('components', {}).items():
            p['comp'][name][0] += m['host_wall_seconds']
            p['comp'][name][1] += m['cuda_stream_seconds']
    result = json.loads((ROOT / tag / unit / 'result.json').read_text())
    total = sum(p['wall'] for p in phases.values())
    out[tag] = dict(seconds=result['seconds'], tokens=result['output_tokens'], E_R=result['E_R'], iteration_wall_total=total,
                    phases={name: dict(iterations=p['n'], wall_seconds=p['wall'], mean_ms=1000 * p['wall'] / p['n'], share=p['wall'] / total,
                                       components_ms_per_iteration={c: dict(host=1000 * v[0] / p['n'], cuda=1000 * v[1] / p['n']) for c, v in sorted(p['comp'].items(), key=lambda kv: -kv[1][0])})
                            for name, p in phases.items()})
(ROOT / 'e1_profile.json').write_text(json.dumps(out, indent=1) + '\n')
for tag, r in out.items():
    print(tag, 'seconds', round(r['seconds'], 2), 'tokens', r['tokens'], 'E_R', r['E_R'])
    for name, p in r['phases'].items():
        top = ', '.join(f"{c} {v['host']:.2f}/{v['cuda']:.2f}" for c, v in list(p['components_ms_per_iteration'].items())[:9])
        print(f"  {name:8s} n={p['iterations']:6d} mean {p['mean_ms']:.2f} ms share {p['share']:.3f} | host/cuda ms: {top}")
