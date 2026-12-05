"""Extract rates from completed, resource-matched base/W4 timing arms."""
import argparse
import json
from pathlib import Path


def rates(root, batch):
    plan = json.loads((root / 'plan.json').read_text())
    config = plan['config']
    if (not config['timing_only'] or config['profile_components'] or config['cuda_launch_blocking']
            or config['diagnostic_cap'] != 4096 or config['k'] != 4):
        raise ValueError(f'Expected timing-only cap4096 k4: {root}')
    arms = []
    for arm in ('bf16_full', 'w4_sparse'):
        unit = root / f'b{batch}_{arm}'
        result = json.loads((unit / 'result.json').read_text())
        if (result['status'] != 'measured' or result['fingerprint'] != plan['fingerprint']
                or result['configuration'] != config or result['unit']['arm'] != arm
                or result['unit']['batch'] != batch or result['completed_scored'] != 60
                or not result['target_weights_unchanged'] or result['integration_gate']['status'] != 'PASS'):
            raise ValueError(f'Incomplete or mismatched arm: {unit}')
        arms.append(result)
    base, fast = arms
    for key in ('target_weight_content_fingerprint', 'kv_capacity', 'charged_resources', 'gpu_total_bytes'):
        if base[key] != fast[key]:
            raise ValueError(f'Unmatched {key}: {root}')
    return dict(source=str(root), batch=batch, workload=config['workload_fingerprint'],
                base_tps=base['output_tokens_per_second'], fast_tps=fast['output_tokens_per_second'],
                ratio=fast['output_tokens_per_second']/base['output_tokens_per_second'],
                scored_ratio=fast['scored_output_tokens_per_second']/base['scored_output_tokens_per_second'],
                wall_ratio=base['seconds']/fast['seconds'], E_R=fast['E_R'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps([rates(root, args.batch) for root in args.roots], indent=2))
