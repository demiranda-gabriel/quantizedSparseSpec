# P7 Task 2: cost of the verification round

Qwen3-8B, one A100, math workload, k = 6 unless stated. Profile runs are instrumented and are used only for the budget; every tokens/s figure is from timing-mode runs with the fair refill option on, two order-alternated repeats, base in each cohort.

## 1. Budget before any change: what a forwards-only loop could give

"Forwards" = CUDA-event time of the model forward (6 draft + 1 verify per round) from the profile runs `prof_b{8,16}_c4096_*` of the pre-change engine. "Round" = mean timing-mode round (6 draft steps + verify enqueue + stall) of the pre-change runs in the Task 2 cohorts.

| Cell | Setting | Round (ms) | Forwards (ms) | Everything else (ms) | of which warp (ms) | Forwards-only bound |
|---|---|---:|---:|---:|---:|---:|
| B8, cap 4,096 | 4-bit alone k6 | 77.9 | 64.7 | 13.2 | 8.1 | 1.20x |
| B8, cap 4,096 | 4-bit + sparse 20% k6 | 72.8 | 59.1 | 13.7 | 8.1 | 1.23x |
| B8, cap 4,096 | base (per step) | 16.0 | 15.0 | 1.0 | 0.9 | 1.07x |
| B16, cap 4,096 | 4-bit alone k6 | 97.4 | 79.7 | 17.8 | 12.1 | 1.22x |
| B16, cap 4,096 | 4-bit + sparse 20% k6 | 86.3 | 68.1 | 18.2 | 12.1 | 1.27x |
| B16, cap 4,096 | base (per step) | 18.1 | 16.8 | 1.3 | 1.2 | 1.08x |

The warp column is the GPU microbenchmark of the original top-k/top-p warp at the row counts of one round (6 calls with B rows, one with 7B rows). It was 61-68% of the non-forward time: a full-vocabulary sort for every sampled row.

## 2. What was changed (all exact; no random draw moved)

1. **Sort-free warp** (`qspec/fast_warp.py`). After top-k the ascending sorted row is known without sorting (−inf padding, then the surviving values), so the same softmax and cumulative sum give the same nucleus decisions; ties follow the stable order of the CUDA sort. The cumulative sum runs on a 16,768-element tail of the row instead of 151,936. GPU microbenchmark (`bench_warp/bench_warp.json`): 89600 synthetic BF16 rows, 47661 with the nucleus boundary inside a tie, all bitwise equal to the original warp, cumulative sums included. Time: 0.89 → 0.40 ms at 8 rows, 1.16 → 0.43 ms at 16 rows, 5.08 → 1.56 ms at 112 rows, 9.91 → 2.64 ms at 224 rows.
2. **Compact categorical draw** (`compact_sample_uniform`). The FP64 CDF search runs over the at most 128 candidate tokens of each row; all partial sums are exact in FP64, so the drawn token is the same. 53760 of 53760 draws equal to the full-row search in the microbenchmark (including u = 0, u just below 1 and thresholds on a CDF step). This also removes the 0.5 ms row-wise scan that batches above 16 used.
3. The existing flat CDF path is now exact-by-argument up to 32 rows (was 16); it is the fallback when the warp takes the reference path.

Instrumented runs recompute the original warp for every warped row and the full-row draw for every sampled row and require equality (asynchronous asserts); timing runs skip only those two comparisons. Not changed: the order and number of random draws, the rejection math, the native update path, any tolerance.

## 3. Before / after (timing mode, repeat 1 / repeat 2)

| B | Cap | Setting | Pre tok/s | Post tok/s | Gain for the same arm | Pre ratio to base | Post ratio to base (new base) | Meets 5% |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 8 | 4,096 | base | 496 / 496 | 512 / 514 | +3.2% / +3.5% | 1.000 / 1.000 | 1.000 / 1.000 | n/a (base) |
| 8 | 4,096 | 4-bit alone k4 | 640 / 636 | 683 / 677 | +6.7% / +6.3% | 1.290 / 1.282 | 1.334 / 1.317 | yes |
| 8 | 4,096 | 4-bit alone k6 | 648 / 653 | 693 / 700 | +6.9% / +7.2% | 1.306 / 1.315 | 1.354 / 1.361 | yes |
| 8 | 4,096 | 4-bit + sparse 20% k4 | 651 / 647 | 695 / 690 | +6.7% / +6.6% | 1.313 / 1.304 | 1.358 / 1.343 | yes |
| 8 | 4,096 | 4-bit + sparse 20% k6 | 658 / 659 | 712 / 709 | +8.2% / +7.7% | 1.327 / 1.328 | 1.391 / 1.381 | yes |
| 16 | 4,096 | base | 874 / 876 | 913 / 914 | +4.5% / +4.3% | 1.000 / 1.000 | 1.000 / 1.000 | n/a (base) |
| 16 | 4,096 | 4-bit alone k4 | 1032 / 1028 | 1123 / 1115 | +8.8% / +8.5% | 1.181 / 1.174 | 1.229 / 1.220 | yes |
| 16 | 4,096 | 4-bit alone k6 | 1036 / 1040 | 1133 / 1138 | +9.4% / +9.5% | 1.185 / 1.187 | 1.240 / 1.245 | yes |
| 16 | 4,096 | 4-bit + sparse 20% k4 | 1091 / 1082 | 1195 / 1186 | +9.6% / +9.6% | 1.248 / 1.236 | 1.309 / 1.298 | yes |
| 16 | 4,096 | 4-bit + sparse 20% k6 | 1109 / 1115 | 1228 / 1224 | +10.8% / +9.8% | 1.269 / 1.273 | 1.345 / 1.340 | yes |
| 32 | 1,024 | base | 1644 / 1647 | 1805 / 1809 | +9.8% / +9.8% | 1.000 / 1.000 | 1.000 / 1.000 | n/a (base) |
| 32 | 1,024 | 4-bit alone k6 | 1747 / 1756 | 2077 / 2087 | +18.8% / +18.9% | 1.063 / 1.066 | 1.150 / 1.154 | yes |
| 32 | 1,024 | 4-bit + sparse 20% k6 | 1735 / 1729 | 2098 / 2071 | +20.9% / +19.8% | 1.056 / 1.050 | 1.162 / 1.145 | yes |

Base got faster too, because it uses the same warp and draw: B8 cap 4,096 +3.2% / +3.5%; B16 cap 4,096 +4.5% / +4.3%; B32 cap 1,024 +9.8% / +9.8%. The post ratios above use the new base of the same cohort.

## 4. What is left between the new engine and the forwards-only bound

| Cell | Setting | Round pre → post (ms) | Forwards (ms) | Left over post (ms) | of which warp | of which the rest | Remaining bound |
|---|---|---:|---:|---:|---:|---:|---:|
| B8, cap 4,096 | 4-bit alone k6 | 77.9 → 72.8 | 64.7 | 8.1 | 3.3 | 4.9 | 1.13x |
| B8, cap 4,096 | 4-bit + sparse 20% k6 | 72.8 → 67.8 | 59.1 | 8.6 | 3.3 | 5.4 | 1.15x |
| B16, cap 4,096 | 4-bit alone k6 | 97.4 → 89.1 | 79.7 | 9.4 | 4.2 | 5.2 | 1.12x |
| B16, cap 4,096 | 4-bit + sparse 20% k6 | 86.3 → 78.2 | 68.1 | 10.1 | 4.2 | 5.9 | 1.15x |

"The rest" (4.9-5.9 ms per round, almost unchanged by this work) is: token sampling on the forward stream (about 0.1-0.25 ms per step), the rejection math on the GPU (gathering q and p, the residual and its row-wise FP64 scan; about 1.2-1.7 ms), and host work between the end of the verify forward and the launch of the next draft forward (native per-request bookkeeping, sparse index selection, preparing and registering the next inputs; the GPU runs no forward meanwhile). The remaining warp is three full-vocabulary passes per row (top-k and two softmaxes) that the exactness argument needs.

Not done: no change to `update_requests` itself (it is native code used through a source patch; its remaining cost is spread over per-request Python), no overlap of the next draft step with rejection (the first draft input depends on the rejection outcome), and no cheaper residual sampling (its sums are not exact in FP64, so a compact scan would not be bitwise identical).

## 5. Validation

- Dense arms (base, 4-bit alone k4 and k6): 8 of 8 cell/arm groups have identical tokens across pre and post engines and both repeats (every scored and filler request, finish reasons included).
- Post-change sparse runs: 10 of 10 companions PASS (CPU decision replay of 16 rounds + held-state audit at 4 VERIFY states with NORMAL(k+1) equality; the audit also recomputes the reference warp from the raw logits and requires bitwise equality with the engine probabilities).
- Instrumented post-change runs (`prof2_*`, 6 runs): reference warp equal on 2572706 of 2572706 warped rows and full-row draw equal on 1586339 of 1586339 sampled rows (async asserts, run completed); q-sentinel PASS on 156904 request-rounds; dense arms token-identical to the pre-change instrumented runs (4 of 4).
- CPU tests: 584 pass (24 new: 7 for the refill option, 17 for the warp and the draw).
