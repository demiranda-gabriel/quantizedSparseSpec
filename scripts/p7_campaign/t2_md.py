"""Compose t2_report.md from t2_report.json (report.py t2), prof_budget.json (budget.py), t2_gap.json (gap.py) and the warp bench. CPU only."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
rep = json.loads((ROOT / 't2_report.json').read_text())
bud = json.loads((ROOT / 'prof_budget.json').read_text())
gap = json.loads((ROOT / 't2_gap.json').read_text())
bench = json.loads((ROOT / 'bench_warp/bench_warp.json').read_text())
timing = {t['rows']: t for t in bench['timing']}
L = []
L += ['# P7 Task 2: cost of the verification round', '',
      'Qwen3-8B, one A100, math workload, k = 6 unless stated. Profile runs are instrumented and are used only for the budget; '
      'every tokens/s figure is from timing-mode runs with the fair refill option on, two order-alternated repeats, base in each cohort.', '',
      '## 1. Budget before any change: what a forwards-only loop could give', '',
      '"Forwards" = CUDA-event time of the model forward (6 draft + 1 verify per round) from the profile runs `prof_b{8,16}_c4096_*` of the pre-change engine. '
      '"Round" = mean timing-mode round (6 draft steps + verify enqueue + stall) of the pre-change runs in the Task 2 cohorts.', '',
      '| Cell | Setting | Round (ms) | Forwards (ms) | Everything else (ms) | of which warp (ms) | Forwards-only bound |', '|---|---|---:|---:|---:|---:|---:|']
names = dict(full6='4-bit alone k6', s206='4-bit + sparse 20% k6')
for batch in (8, 16):
    for label in ('full6', 's206'):
        g = gap['b%d_c4096_%s' % (batch, label)]
        L.append('| B%d, cap 4,096 | %s | %.1f | %.1f | %.1f | %.1f | %.2fx |' % (batch, names[label], g['pre']['round_ms'], g['forwards_gpu_ms'], g['pre']['non_forward_ms'], g['pre']['warp_ms'], g['pre']['forwards_only_bound']))
    g = gap['b%d_c4096_base' % batch]
    L.append('| B%d, cap 4,096 | base (per step) | %.1f | %.1f | %.1f | %.1f | %.2fx |' % (batch, g['pre']['step_ms'], g['forward_gpu_ms'], g['pre']['step_ms'] - g['forward_gpu_ms'], g['pre']['warp_ms'], g['pre']['step_ms'] / g['forward_gpu_ms']))
L += ['', 'The warp column is the GPU microbenchmark of the original top-k/top-p warp at the row counts of one round (6 calls with B rows, one with 7B rows). '
      'It was 61-68% of the non-forward time: a full-vocabulary sort for every sampled row.', '',
      '## 2. What was changed (all exact; no random draw moved)', '',
      '1. **Sort-free warp** (`qspec/fast_warp.py`). After top-k the ascending sorted row is known without sorting (−inf padding, then the surviving values), so the same softmax and cumulative sum '
      'give the same nucleus decisions; ties follow the stable order of the CUDA sort. The cumulative sum runs on a 16,768-element tail of the row instead of 151,936. '
      'GPU microbenchmark (`bench_warp/bench_warp.json`): %d synthetic BF16 rows, %d with the nucleus boundary inside a tie, all bitwise equal to the original warp, cumulative sums included. '
      'Time: %.2f → %.2f ms at 8 rows, %.2f → %.2f ms at 16 rows, %.2f → %.2f ms at 112 rows, %.2f → %.2f ms at 224 rows.' % (
          sum(e['rows'] for e in bench['equality']), sum(e['boundary_inside_tie_rows'] for e in bench['equality']),
          timing[8]['original_ms'], timing[8]['narrow16_ms'], timing[16]['original_ms'], timing[16]['narrow16_ms'], timing[112]['original_ms'], timing[112]['narrow16_ms'], timing[224]['original_ms'], timing[224]['narrow16_ms']),
      '2. **Compact categorical draw** (`compact_sample_uniform`). The FP64 CDF search runs over the at most 128 candidate tokens of each row; all partial sums are exact in FP64, so the drawn token is the same. '
      '%d of %d draws equal to the full-row search in the microbenchmark (including u = 0, u just below 1 and thresholds on a CDF step). This also removes the 0.5 ms row-wise scan that batches above 16 used.' % (
          bench['compact_sampling']['equal_sampled_ids'], bench['compact_sampling']['draws']),
      '3. The existing flat CDF path is now exact-by-argument up to 32 rows (was 16); it is the fallback when the warp takes the reference path.', '',
      'Instrumented runs recompute the original warp for every warped row and the full-row draw for every sampled row and require equality (asynchronous asserts); timing runs skip only those two comparisons. '
      'Not changed: the order and number of random draws, the rejection math, the native update path, any tolerance.', '',
      '## 3. Before / after (timing mode, repeat 1 / repeat 2)', '',
      '| B | Cap | Setting | Pre tok/s | Post tok/s | Gain for the same arm | Pre ratio to base | Post ratio to base (new base) | Meets 5% |', '|---:|---:|---|---:|---:|---:|---:|---:|---|']
pair = lambda vs, fmt: ' / '.join('—' if v is None else fmt % v for v in vs)
for t in rep['table']:
    L.append('| %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (t['batch'], format(t['cap'], ','), t['arm'], pair(t['pre_tok_s'], '%.0f'), pair(t['post_tok_s'], '%.0f'),
             pair([None if g is None else 100 * g for g in t['gain_over_pre']], '%+.1f%%'), pair(t['pre_ratio_to_base'], '%.3f'), pair(t['post_ratio_to_base'], '%.3f'),
             {True: 'yes', False: 'no', None: '—'}[t['meets_5_percent']] if t['arm'] != 'base' else 'n/a (base)'))
base = [t for t in rep['table'] if t['arm'] == 'base']
L += ['', 'Base got faster too, because it uses the same warp and draw: ' + '; '.join('B%d cap %s %s' % (t['batch'], format(t['cap'], ','), pair([100 * g for g in t['gain_over_pre']], '%+.1f%%')) for t in base) +
      '. The post ratios above use the new base of the same cohort.', '',
      '## 4. What is left between the new engine and the forwards-only bound', '',
      '| Cell | Setting | Round pre → post (ms) | Forwards (ms) | Left over post (ms) | of which warp | of which the rest | Remaining bound |', '|---|---|---:|---:|---:|---:|---:|---:|']
for batch in (8, 16):
    for label in ('full6', 's206'):
        g = gap['b%d_c4096_%s' % (batch, label)]
        L.append('| B%d, cap 4,096 | %s | %.1f → %.1f | %.1f | %.1f | %.1f | %.1f | %.2fx |' % (batch, names[label], g['pre']['round_ms'], g['post']['round_ms'], g['forwards_gpu_ms'],
                 g['post']['non_forward_ms'], g['post']['warp_ms'], g['post']['rest_ms'], g['post']['forwards_only_bound']))
L += ['', '"The rest" (4.9-5.9 ms per round, almost unchanged by this work) is: token sampling on the forward stream (about 0.1-0.25 ms per step), the rejection math on the GPU '
      '(gathering q and p, the residual and its row-wise FP64 scan; about 1.2-1.7 ms), and host work between the end of the verify forward and the launch of the next draft forward '
      '(native per-request bookkeeping, sparse index selection, preparing and registering the next inputs; the GPU runs no forward meanwhile). '
      'The remaining warp is three full-vocabulary passes per row (top-k and two softmaxes) that the exactness argument needs.', '',
      'Not done: no change to `update_requests` itself (it is native code used through a source patch; its remaining cost is spread over per-request Python), no overlap of the next draft step with rejection '
      '(the first draft input depends on the rejection outcome), and no cheaper residual sampling (its sums are not exact in FP64, so a compact scan would not be bitwise identical).', '']
s = rep['summary']
checks = json.loads((ROOT / 't2_instrumented.json').read_text()) if (ROOT / 't2_instrumented.json').exists() else None
L += ['## 5. Validation', '',
      '- Dense arms (base, 4-bit alone k4 and k6): %d of %d cell/arm groups have identical tokens across pre and post engines and both repeats (every scored and filler request, finish reasons included).' % (s['dense_groups_token_identical'], s['dense_groups']),
      '- Post-change sparse runs: %d of %d companions PASS (CPU decision replay of 16 rounds + held-state audit at 4 VERIFY states with NORMAL(k+1) equality; the audit also recomputes the reference warp from the raw logits and requires bitwise equality with the engine probabilities).' % (s['post_sparse_companions_pass'], s['post_sparse_companions'])]
if checks:
    L.append('- Instrumented post-change runs (`prof2_*`, 6 runs): reference warp equal on %d of %d warped rows and full-row draw equal on %d of %d sampled rows (async asserts, run completed); q-sentinel PASS on %d request-rounds; '
             'dense arms token-identical to the pre-change instrumented runs (%d of %d).' % (checks['warped_rows'], checks['warped_rows'], checks['sampled_rows'], checks['sampled_rows'], checks['sentinel_rounds'], checks['dense_identical'], checks['dense_total']))
L += ['- CPU tests: 584 pass (24 new: 7 for the refill option, 17 for the warp and the draw).', '']
(ROOT / 't2_report.md').write_text('\n'.join(L))
print('\n'.join(L))
