"""Run both samplers on live 8B inputs. The audit wall time includes the oracle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from qspec.generation import PROJECT, atomic_json
from qspec.sparsespec_build import assert_compute_node, build_environment
from qspec.sparsespec_check import fingerprint


def worker():
    import real_8b_worker
    from qspec import real_modes
    from qspec_archive.overhead_audit import AuditedSampler
    samplers = []

    def create(engine):
        sampler = AuditedSampler(engine)
        samplers.append(sampler)
        return sampler

    real_modes.ModeSampler = create
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    real_8b_worker.main()
    sampler, = samplers
    checked = dict(sampler.checked)
    result = json.loads((out / 'result.json').read_text())
    if (not checked.get('corrections') or not checked.get('bonuses')
            or checked['corrections'] + checked['bonuses'] != result['round_count']
            or sampler.reference.sentinel_rounds != result['round_count']):
        raise ValueError('Incomplete fixed-input comparison')
    atomic_json(out/'audit.json', dict(status='PASS', plan=result['fingerprint'], **checked,
        request_rounds=result['round_count'], observations=result['completed_scored']))


def launch():
    from benchmark_real_8b import make_plan
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-plan', required=True, type=Path)
    parser.add_argument('--arm', choices=('w4_sparse','w4_full'), default='w4_sparse')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    assert_compute_node()
    original = json.loads(args.source_plan.read_text())
    config = original['config']
    if fingerprint({key: value for key, value in original.items() if key != 'fingerprint'}) != original['fingerprint']:
        raise ValueError('Corrupt source plan')
    out = args.out.resolve()
    settings = SimpleNamespace(workload=Path(config['workload_path']), manifest=Path(config['draft_manifest']),
        native_gate=Path(config['native_gate']['path']), batches='8,16', arms=args.arm, k=config['k'],
        budget_ratio=config['budget'], min_budget=config['min_budget'],
        mem_fraction=config['mem_fraction'], reserve_gib=5., arm_seconds=500, diagnostic_cap=64,
        timing_only=True, profile_components=True, launch_blocking=False, stage_rows=True, parallel_cdf=True,
        fold_stall=True)
    plan = make_plan(settings, out)
    for path in ('qspec/overhead_audit.py', 'scripts/audit_overhead_live.py'):
        plan['source_hashes'][path] = fingerprint((SOURCE/path).read_text())
    plan['config']['held_input_oracle'] = 'NativeRealSampler with independent per-observation RNGs'
    plan['scope'] = 'Fixed-input diagnostic only'
    plan['fingerprint'] = fingerprint({key: value for key, value in plan.items() if key != 'fingerprint'})
    path = out/'plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Changed audit plan')
    atomic_json(path, plan)
    env = build_environment(PROJECT, PROJECT/'build_cache/sparsespec/native')
    env.update(PYTHONPATH=os.pathsep.join([plan['config']['overlay_path'], str(SOURCE), env['PYTHONPATH']]),
               LOCAL_RANK='0', LOCAL_WORLD_SIZE='1', PYTHONOPTIMIZE='0', VLLM_MARLIN_USE_ATOMIC_ADD='0',
               CUDA_LAUNCH_BLOCKING='0')
    env.pop('VLLM_MARLIN_INPUT_DTYPE', None)
    for unit in plan['units']:
        target = out/unit['name']
        if (target/'audit.json').exists():
            continue
        target.mkdir(exist_ok=True)
        with (target/'worker.log').open('a') as log:
            subprocess.run([str(PROJECT/'code/envs/sparsespec/.venv/bin/python'), __file__, 'worker',
                '--plan', str(path), '--unit', unit['name'], '--out', str(target)], env=env,
                cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1350)


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        del sys.argv[1]
        worker()
    else:
        launch()
