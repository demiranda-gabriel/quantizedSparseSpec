"""Start one side of the demo on the current GPU: `base` (unmodified model) or `fast` (4-bit + sparse draft, k=7).

Run inside a GPU job, from the project directory:
    code/envs/hf/.venv/bin/python code/demo/launch.py --side base --session results/demo/session
It builds the engine environment exactly as the benchmark controller does and starts worker.py.
Needs the two finished headline runs of README "Level 2" (their plan.json files are reused).
"""
import argparse, hashlib, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.generation import PROJECT
from qspec.sparsespec_build import assert_compute_node, build_environment

RUNS = dict(base='8b_b8_c8192_r1_base', fast='8b_b8_c8192_r1_q4_sparse20_k7')


def find_grid():
    """Where the two headline runs are: $QSPEC_DEMO_GRID, else $QSPEC_GRID, else results/poster_grid (where
    run_all.sh writes), else results/release_check (the authors' release check)."""
    names = [os.environ.get('QSPEC_DEMO_GRID'), os.environ.get('QSPEC_GRID'), 'results/poster_grid', 'results/release_check']
    for name in filter(None, names):
        if all((PROJECT / name / run / 'DONE').exists() for run in RUNS.values()): return PROJECT / name
    raise SystemExit('No finished headline runs found. Run first, from the project directory:\n'
                     '  bash code/experiments/poster/run_all.sh ' + ' '.join(RUNS.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--side', choices=sorted(RUNS), required=True); p.add_argument('--session', type=Path, required=True)
    p.add_argument('--grid', type=Path, help='directory with the two finished headline runs (default: see find_grid)')
    a = p.parse_args(); assert_compute_node(); a.grid = a.grid or find_grid()
    run = (a.grid / RUNS[a.side]).resolve(); plan = run / 'plan.json'
    import json
    cfg = json.loads(plan.read_text())['config']
    env = build_environment(PROJECT, PROJECT / 'build_cache/sparsespec/native')
    # Same private kernel cache as the finished run, so nothing is recompiled.
    env['FLASHINFER_WORKSPACE_BASE'] = str(PROJECT / 'build_cache/sparsespec/isolated_runs' / hashlib.sha256(str(run).encode()).hexdigest()[:20])
    env.update(PYTHONPATH=os.pathsep.join([cfg['overlay_path'], str(PROJECT / 'code'), env['PYTHONPATH']]),
               LOCAL_RANK='0', LOCAL_WORLD_SIZE='1', PYTHONOPTIMIZE='0', VLLM_MARLIN_USE_ATOMIC_ADD='0', CUDA_LAUNCH_BLOCKING='0')
    env.pop('VLLM_MARLIN_INPUT_DTYPE', None)
    session = a.session.resolve(); (session / a.side).mkdir(parents=True, exist_ok=True)
    with (session / a.side / 'worker.log').open('a') as log:
        code = subprocess.call([str(PROJECT / 'code/envs/sparsespec/.venv/bin/python'), str(Path(__file__).with_name('worker.py')),
                                '--plan', str(plan), '--side', a.side, '--session', str(session)], env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    sys.exit(code)


if __name__ == '__main__': main()
