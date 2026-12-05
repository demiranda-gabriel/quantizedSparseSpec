"""Summarize phase and inclusive component times per logical iteration."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median


def summarize(root):
    durations = defaultdict(list)
    components = defaultdict(lambda: defaultdict(Counter))
    result = json.loads((root / 'result.json').read_text())
    if result['status'] != 'measured':
        raise ValueError(f'Incomplete unit: {root}')
    with (root / 'iterations.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            phase = row['phase']
            durations[phase].append(row['wall_seconds'] * 1000)
            for name, metrics in row.get('components', {}).items():
                components[phase][name].update(metrics)
    phases = {}
    for phase, times in durations.items():
        phases[phase] = dict(count=len(times), mean_ms=mean(times), median_ms=median(times),
            components={name: {key.replace('_seconds', '_ms'): value * 1000 / len(times)
                               for key, value in metrics.items() if key.endswith('_seconds')}
                        for name, metrics in components[phase].items()})
    return dict(source=str(root), fingerprint=result['fingerprint'], phases=phases,
                tokens_per_second=result['output_tokens_per_second'], profiled=result['profile_components'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('units', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps([summarize(unit) for unit in args.units], indent=2) + '\n')
