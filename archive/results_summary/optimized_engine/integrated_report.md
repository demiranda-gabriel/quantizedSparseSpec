# Qwen3-8B integrated four-arm benchmark

All-slot output tokens/s include scored and filler requests. Each ratio uses the BF16 full base from the same cap, batch and repeat. E[R] counts committed tokens per request-round. The workload is 30 math problems × two seeds, temperature 0.6 and k=4. All arms ran timing-only with staged sampling inputs, the parallel post-nucleus CDF and the folded VERIFY completion enabled.

| Cap | Batch | Run | Arm | tok/s | vs base | E[R] | Base step ms | Draft step ms | Verify ms | Bookkeeping ms |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 8 | 1 | bf16_full | 494.37 | 1.0000 | — | 15.998 | — | — | — |
| 4096 | 8 | 1 | bf16_sparse | 427.27 | 0.8643 | 4.4531 | — | 11.719 | 14.743 | 21.028 |
| 4096 | 8 | 1 | w4_sparse | 631.61 | 1.2776 | 4.3857 | — | 6.509 | 7.810 | 20.960 |
| 4096 | 8 | 1 | w4_full | 637.48 | 1.2895 | 4.7147 | — | 7.510 | 9.150 | 19.205 |
| 4096 | 8 | 2 | bf16_full | 495.03 | 1.0000 | — | 15.990 | — | — | — |
| 4096 | 8 | 2 | bf16_sparse | 426.36 | 0.8613 | 4.4545 | — | 11.724 | 14.746 | 20.997 |
| 4096 | 8 | 2 | w4_sparse | 629.67 | 1.2720 | 4.3758 | — | 6.510 | 7.821 | 20.995 |
| 4096 | 8 | 2 | w4_full | 636.82 | 1.2864 | 4.7147 | — | 7.508 | 9.169 | 19.260 |
| 4096 | 16 | 1 | bf16_full | 859.69 | 1.0000 | — | 18.166 | — | — | — |
| 4096 | 16 | 1 | bf16_sparse | 755.70 | 0.8790 | 4.4541 | — | 12.354 | 15.586 | 27.111 |
| 4096 | 16 | 1 | w4_sparse | 1039.36 | 1.2090 | 4.3650 | — | 7.268 | 8.802 | 27.210 |
| 4096 | 16 | 1 | w4_full | 1005.87 | 1.1700 | 4.7156 | — | 9.253 | 11.480 | 24.232 |
| 4096 | 16 | 2 | bf16_full | 859.89 | 1.0000 | — | 18.181 | — | — | — |
| 4096 | 16 | 2 | bf16_sparse | 754.55 | 0.8775 | 4.4517 | — | 12.368 | 15.594 | 27.106 |
| 4096 | 16 | 2 | w4_sparse | 1032.59 | 1.2008 | 4.3642 | — | 7.285 | 8.806 | 27.137 |
| 4096 | 16 | 2 | w4_full | 1005.58 | 1.1694 | 4.7156 | — | 9.255 | 11.506 | 24.227 |
| 8192 | 8 | 1 | bf16_full | 459.11 | 1.0000 | — | 17.306 | — | — | — |
| 8192 | 8 | 1 | bf16_sparse | 420.24 | 0.9153 | 4.4846 | — | 11.766 | 14.782 | 22.996 |
| 8192 | 8 | 1 | w4_sparse | 609.98 | 1.3286 | 4.4010 | — | 6.552 | 7.844 | 23.160 |
| 8192 | 8 | 1 | w4_full | 578.01 | 1.2590 | 4.7282 | — | 8.452 | 10.409 | 20.563 |

### W4 comparison

- At cap 4096 and batch 8, the speedups were `w4_sparse` 1.272–1.278× and `w4_full` 1.286–1.290× versus the matched base.
- At cap 4096 and batch 16, the speedups were `w4_sparse` 1.201–1.209× and `w4_full` 1.169–1.170× versus the matched base.
- At cap 8192 and batch 8, the speedups were `w4_sparse` 1.329× and `w4_full` 1.259× versus the matched base.

Phase times are arithmetic means of the host wall intervals in each arm’s iteration ledger. A dash marks an inapplicable phase. Prefill/refill contribute to throughput and are excluded from the steady-step columns. In the optimized asynchronous loop the logical bookkeeping phase includes time waiting for outstanding VERIFY GPU work. The full steady round takes 4 × draft + verify + bookkeeping.

The W4 full-attention arm uses packed draft weights and native tag-0 full-context attention. It skips sparse selection and the VERIFY score rematerialization that feeds selection. Every timing arm completed all 60 scored observations, passed its integration and target-weight checks and used matched charged resources. Cap 8192 was measured once at batch 8. Batch 16 at that cap exceeds the matched KV capacity.

## Fixed-input oracle

| Batch | Logit rows | Accepted proposals | Corrections | Bonuses | Request-rounds |
|---:|---:|---:|---:|---:|---:|
| 8 | 14917 | 3298 | 82 | 790 | 872 |
| 16 | 16031 | 3333 | 81 | 799 | 880 |

The cap64 oracle compares optimized and original samplers on identical live inputs with independent seeded RNG streams, including the actual gathered q/proposals, corrections and bonuses. Its timing is excluded. This checks incremental sampler parity. The existing independent sparse trajectory and dense-reference gates retain their prior results.

At cap 4096 the following independent W4 full-attention comparisons use all scored completion IDs and per-request rejection/rollback ledgers.

| Batch | Reference | Candidate | Identical completions / 60 | Identical round ledgers / 60 |
|---:|---|---|---:|---:|
| 8 | unoptimized | integrated run 1 | 60 | 60 |
| 8 | integrated run 1 | integrated run 2 | 60 | 60 |
| 16 | unoptimized | integrated run 1 | 60 | 60 |
| 16 | integrated run 1 | integrated run 2 | 60 | 60 |

## HQ restart exclusions

The HQ server restarted at 20:23 UTC on November 25. Three original controllers retained their locks while HQ started replacement instances. Only units already complete before 20:23 were retained from the original roots. After the orphan locks cleared at 20:37 UTC, six timings were measured in fresh `_postrestart` roots. Their original pre-restart BF16 full measurements supply the matched denominators.

| Cap | Batch | Repeat | Running at restart | Remeasured arms | HQ job |
|---:|---:|---:|---|---|---:|
| 4096 | 8 | 2 | bf16_sparse | bf16_sparse, w4_sparse, w4_full | 7708 |
| 4096 | 16 | 2 | w4_sparse | w4_sparse, w4_full | 7709 |
| 8192 | 8 | 1 | w4_full | w4_full | 7710 |

The runs used merge commit `1565629` on `astra/overhead`. Each `results/P3_astra/integrated_<cap>_b<batch>_r<run>/` directory contains its plan, result, rounds and iteration ledgers. Rebuild with `python3 code_astra/scripts/report_integrated_8b.py` from `final_project`.

The comma-list option was `--arms bf16_full,bf16_sparse,w4_sparse,w4_full`. Omitting it selects the original three. Timing runs used `--stage-rows --parallel-cdf --fold-stall --timing-only`, budget fraction 0.05 and minimum 128. Repeat numbers identify separate executions with the same canonical arm order. Each completed arm is a checkpoint. An allocation resume can use a different physical A100.
