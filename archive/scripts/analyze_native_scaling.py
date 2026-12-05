"""P2.4 CPU-only independent audit and S(b,L) table from P2.2 artifacts."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT,atomic_json
from qspec_archive.scaling_analysis import analyze,fingerprint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();root=a.run.resolve();out=a.out.resolve()
    if root==out:parser.error('Use a separate analysis output directory')
    plan=json.loads((root/'plan.json').read_text())
    for name,sha in plan['source_hashes'].items():
        if fingerprint((PROJECT/'code'/name).read_text())!=sha:raise ValueError(f'Frozen producer source changed:{name}')
    paths=sorted(root.glob('*/result.json'));results=[json.loads(p.read_text()) for p in paths]
    if any(p.parent.name!=r['unit']['name'] for p,r in zip(paths,results)):raise ValueError('Result directory/unit identity differs')
    report=analyze(plan,results)
    report['artifact_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'plan.json',*paths]}
    report['analysis_source_sha256']={name:hashlib.sha256((PROJECT/'code'/name).read_bytes()).hexdigest() for name in
                                     ('scripts/analyze_native_scaling.py','qspec/scaling_analysis.py')}
    out.mkdir(parents=True,exist_ok=True);atomic_json(out/'scaling_audit.json',report)
    columns=['batch','context','k','scheduler','measured_speedup','full_ms_per_loop','pillar_ms_per_loop',
             'loop_time_ratio','full_output_per_request_per_loop','pillar_output_per_request_per_loop','scenario_S_R6p5','scenario_S_R7p5',
             'k_plus_2_steady_speedup','k_plus_2_break_even_loop_ratio','measured_minus_steady','pillar_padding_fraction']
    with (out/'speedup.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(report['pairs'])
    lines=['# P2 scaling audit','',f'Coverage:{report["present_units"]}/{report["expected_units"]};{report["status"]}. Native strict correctness FAIL unchanged.','',
           '| b | L | k | Layout | Measured S | Full ms/loop | Pillar ms/loop | Conditional k+2 S | Scenario R6.5 | Scenario R7.5 | Padded rows / actual |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in report['pairs']:
        steady=f'{r["k_plus_2_steady_speedup"]:.3f}' if r['k_plus_2_steady_speedup'] is not None else 'unavailable'
        scenarios=['unavailable' if r[key] is None else f'{r[key]:.3f}' for key in ('scenario_S_R6p5','scenario_S_R7p5')]
        lines.append(f'| {r["batch"]} | {r["context"]} | {r["k"]} | {r["scheduler"]} | {r["measured_speedup"]:.3f} | {r["full_ms_per_loop"]:.3f} | {r["pillar_ms_per_loop"]:.3f} | {steady} | {scenarios[0]} | {scenarios[1]} | {r["pillar_padding_fraction"]:.3f} |')
    lines+=['','Measured S = (Pillar output slots/engine seconds)/(full output slots/engine seconds).',
            'Exact loop identity: S=(Pillar slots/request/loop)/(full slots/request/loop) × full ms/loop / Pillar ms/loop.',
            'Conditional steady approximation: S≈R/(k+2)/(full slots/request/loop) × full ms/loop / Pillar ms/loop.',
            'R6.5/R7.5 columns are fixed-cost sensitivity scenarios, not measured reasoning speed. R>k+1 is unavailable.',
            'Pure-phase cycle = k*draft host-loop mean + verify host-loop mean + STALL host-loop mean + boundary remainder per cycle.',
            'Async waits can fall in STALL. Model CUDA events are nested and are never added to those host-loop costs.',
            'Mixed-phase scheduling uses its frozen observed loop mix; it does not supply isolated VERIFY/STALL costs.',
            'All scheduler loops count, including STALL-only loops. Raw endpoints, phase/model spans, occupancy, contexts and skips are retained in JSON.',
            'Round aggregates are not independently replayed: this producer exports no raw verifier ledger. Finite boundaries can cut cycles.',
            'No iteration bootstrap, model-equivalence test or CPU-overhead attribution is implied.','',
            '## Coverage','']
    lines += [f'- {r["unit"]["name"]}: {r["status"]}' for r in report['coverage']]
    (out/'scaling_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=report['status'],present=report['present_units'],expected=report['expected_units'],pairs=len(report['pairs']))))


if __name__=='__main__':main()
