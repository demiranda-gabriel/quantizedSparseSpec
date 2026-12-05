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

The GATE and MANIFEST paths are per-GPU proof files that must exist before a run is accepted. They are read
from results/proofs (or $QSPEC_PROOFS); docs/reproduce.md gives the commands that create them.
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
COMMIT = subprocess.run(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True).stdout.strip()
ARM = dict(base='bf16_full', q4='w4_full', sparse20='bf16_sparse', q4_sparse20='w4_sparse')
SPARSE = ('sparse20', 'q4_sparse20')
M8, M17 = 'Qwen/Qwen3-8B', 'Qwen/Qwen3-1.7B'
WORKLOADS = CODE + '/experiments/poster/data/workloads'      # the 60 requests of each run, committed
PROOFS = os.environ.get('QSPEC_PROOFS', 'results/proofs')   # per-GPU proof files, see docs/reproduce.md section 1
# Attention-kernel proof per (model, draft length). k=8 is rejected on Qwen3-8B (the upstream score kernel has a
# 32-row tile and k=8 needs 36 rows), so k=7 is the largest draft length that fits.
GATE = {(m, k): '%s/native_%s_k%d/capacity_kernel_gate/result.json' % (PROOFS, t, k)
        for m, t, kk in ((M8, '8b', (2, 3, 4, 6, 7)), (M17, '1p7b', (4, 6))) for k in kk}
# 4-bit kernel proof per batch size: one file covers batch 8, 16 and 32; batch 4 and 24 have their own.
MANIFEST8 = {4: PROOFS + '/marlin_8b_b4/marlin_manifest.json', 24: PROOFS + '/marlin_8b_b24/marlin_manifest.json'}
MANIFEST8_DEFAULT = PROOFS + '/marlin_8b/marlin_manifest.json'
MANIFEST17 = PROOFS + '/marlin_1p7b/marlin_manifest.json'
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
        workload = WORKLOADS + ('/qwen3_8b_cap16384.json' if cap == 16384 else '/qwen3_8b.json')
        manifest = MANIFEST8.get(batch, MANIFEST8_DEFAULT)
    else:
        workload = WORKLOADS + '/qwen3_1p7b.json'
        manifest = MANIFEST17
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
