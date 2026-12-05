"""Plan of the poster's measurement grid: one entry per run, written as JSON. CPU only.

Usage, from the project directory:  python3 code/experiments/poster/plan.py   -> writes <grid>/jobs.json
(<grid> is results/poster_grid, or $QSPEC_GRID).

Design of the grid
- A *cohort* is one (model, batch size, answer cap, repeat). Every cohort contains its own run of the full
  model ("base"); a draft's speedup is its tokens per second divided by the base of the same cohort.
- Two repeats per cohort; the second runs the settings in reverse order.
- Timing runs use --timing-only (no per-token probability recording). The 45 "profile" runs repeat the
  three panel workloads with GPU timers on, for the per-step times of poster panel 1.
- Settings: base = bf16_full, q4 = w4_full (4-bit weights), sparse20 = bf16_sparse (sparse attention, 20% of
  the context), q4_sparse20 = w4_sparse (both). The right-hand names are the engine's --arms values.

The GATE and MANIFEST paths are per-GPU proof files that must exist before a run is accepted; the paths below
are where the authors' proofs were written. docs/reproduce.md gives the commands that create them.
"""
import json
import os
import subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                      # <project>/code/experiments/poster -> <project>
GRID = PROJECT / os.environ.get('QSPEC_GRID', 'results/poster_grid')   # run directories, job list, receipts
REL = GRID.relative_to(PROJECT)
CODE = 'code'
COMMIT = subprocess.run(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
ARM = dict(base='bf16_full', q4='w4_full', sparse20='bf16_sparse', q4_sparse20='w4_sparse')
SPARSE = ('sparse20', 'q4_sparse20')
M8, M17 = 'Qwen/Qwen3-8B', 'Qwen/Qwen3-1.7B'
GATE = {
    (M8, 2): 'results/P6_astra/native_8b_k2/capacity_kernel_gate/result.json',
    (M8, 3): 'results/P6_astra/native_8b_k3/capacity_kernel_gate/result.json',
    (M8, 4): 'results/P7_perf/native_8b_k4/capacity_kernel_gate/result.json',
    (M8, 6): 'results/P6_astra/native_8b_k6/capacity_kernel_gate/result.json',
    # k=8 is rejected on Qwen3-8B (native score tile: packed_Q=36 > CTA_TILE_Q=32); k=7 is the largest that fits.
    (M8, 7): str(REL / 'native_8b_k7/capacity_kernel_gate/result.json'),     # proof made for this grid
    # Qwen3-1.7B proofs made for this grid
    (M17, 4): str(REL / 'native_1p7b_k4/capacity_kernel_gate/result.json'),
    (M17, 6): str(REL / 'native_1p7b_k6/capacity_kernel_gate/result.json'),
}
MANIFEST8 = {4: 'results/P4_astra/marlin_8b_b4/marlin_manifest.json', 24: 'results/P6_astra/marlin_b24/marlin_manifest.json'}
PANEL = ((32, 1024), (16, 4096), (8, 8192))
CELLS8 = PANEL + ((4, 16384), (8, 4096), (16, 2048), (24, 2048), (16, 1024), (24, 1024))
# Light-load cells below the memory limit (added 2026-12-02): do the best draft and draft length change at small batch?
# Reduced arms: sparse attention alone lost in all nine cells above, so it is not run here.
CELLS8_LOW = ((8, 1024), (8, 2048), (4, 1024), (4, 2048), (4, 4096), (4, 8192))
CELLS17 = ((8, 8192), (16, 8192), (16, 16384), (8, 16384))  # (16,16384) does not fit the matched KV pool (266,240 > 225,709 pages); (8,16384) replaces it


def tag(model):
    return '8b' if model == M8 else '1p7b'


def run(name, model, setting, batch, cap, k, profile=False):
    gk = k if k else 4          # base: k only selects the gate file; no speculation
    if model == M8:
        workload = 'results/P5_astra/workload/workload.json' if cap == 16384 else 'results/P2/real_workload_8b/workload.json'
        manifest = MANIFEST8.get(batch, 'results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json')
    else:
        workload = 'results/P2/real_workload_1p7b/workload.json'
        manifest = 'results/P2/marlin_gate/marlin_manifest.json'
    args = [CODE + '/scripts/run_isolated_jit.py', '--', CODE + '/scripts/benchmark_real_8b.py', '--model', model,
            '--workload', workload, '--manifest', manifest, '--native-gate', GATE[model, gk], '--batches', batch, '--k', gk,
            '--arms', ARM[setting]] + (['--diagnostic-cap', cap] if cap < 16384 else []) + [
            '--budget-ratio', '.2', '--mem-fraction', '.85', '--reserve-gib', '5',
            '--arm-seconds', '2300', '--max-seconds', '2800', '--stage-rows', '--parallel-cdf', '--fold-stall',
            '--profile-components' if profile else '--timing-only', '--refill-chunk-per-event', '--out', str(REL / name)]
    return dict(name=name, model=model, setting=setting, batch=batch, cap=cap, k=k, profile=profile,
                validate=(setting in SPARSE and not profile), args=[str(a) for a in args])


def ks(model, cell):
    if model == M8 and cell in PANEL:
        return (2, 3, 4, 6, 7)
    if model == M8 and cell in CELLS8_LOW:
        return (4, 6, 7)
    return (4, 6)


def arms(model, cell=None):
    if cell in CELLS8_LOW:
        return ('q4', 'q4_sparse20')
    return ('q4', 'sparse20', 'q4_sparse20') if model == M8 else ('q4', 'q4_sparse20')


def plan():
    cohorts = []
    for model, cells in ((M8, PANEL), (M8, CELLS8[3:]), (M17, CELLS17), (M8, CELLS8_LOW)):   # priority order
        for batch, cap in cells:
            for rep in (1, 2):
                jobs = [('base', None)] + [(s, k) for k in ks(model, (batch, cap)) for s in arms(model, (batch, cap))]
                jobs = [run('%s_b%d_c%d_r%d_%s' % (tag(model), batch, cap, rep, s + ('_k%d' % k if k else '')), model, s, batch, cap, k)
                        for s, k in jobs]
                cohorts.append(jobs if rep == 1 else jobs[::-1])
    prof = [run('prof_8b_b%d_c%d_%s_k%d' % (b, c, s, k), M8, s, b, c, k, profile=True)
            for b, c in PANEL for k in (2, 3, 4, 6, 7) for s in arms(M8)]
    return [j for c in cohorts for j in c], prof


if __name__ == '__main__':
    timing, prof = plan()
    GRID.mkdir(parents=True, exist_ok=True)
    (GRID / 'jobs.json').write_text(json.dumps(dict(commit=COMMIT, code=CODE, timing=timing, profile=prof), indent=1) + '\n')
    print(len(timing), 'timing jobs,', sum(j['validate'] for j in timing), 'with companion,', len(prof), 'profile jobs')
