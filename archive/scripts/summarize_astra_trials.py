"""Build the before/after rate, phase, and same-seed comparison table."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from compare_overhead_records import compare
from paired_overhead_rates import rates

RESULTS = Path(__file__).resolve().parents[2] / 'results'


def phase_ms(root):
    phases = defaultdict(list)
    with (root/'iterations.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            phases[row['phase']].append(row['wall_seconds']*1000)
    return {phase: mean(times) for phase, times in phases.items()}


def build():
    report = []
    for batch in (8, 16):
        baseline = RESULTS/'P2'/f'real_8b_v4_cap4096_timing_b{batch}_r1'
        repeat = RESULTS/'P2'/f'real_8b_v4_cap4096_timing_b{batch}_repeat_r1'
        for index, root in enumerate([baseline, repeat, *(RESULTS/'P3_astra'/f'optimized_b{batch}_r{rep}'
                                                          for rep in (1, 2))]):
            row = rates(root, batch)
            row['variant'] = 'baseline' if index < 2 else 'optimized'
            row['repeat'] = index % 2 + 1
            row['phase_ms'] = {}
            row['replay_vs_baseline'] = {}
            for arm in ('bf16_full', 'w4_sparse'):
                name = f'b{batch}_{arm}'
                row['phase_ms'][arm] = phase_ms(root/name)
                if index:
                    row['replay_vs_baseline'][arm] = compare(baseline/name, root/name)
            spec = row['phase_ms']['w4_sparse']
            row['mean_round_ms'] = 4*spec['draft'] + spec['verify'] + spec['stall']
            report.append(row)
    if len({row['workload'] for row in report}) != 1:
        raise ValueError('Unmatched workload')
    return report


if __name__ == '__main__':
    (RESULTS/'P3_astra'/'trials.json').write_text(json.dumps(build(), indent=2) + '\n')
