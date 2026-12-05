# Qwen3-1.7B on 60 real requests

Each repeat uses the same 60 scored observations, temperature 0.6, k=8 and an answer cap of 16,384. All-slot throughput includes filler requests. Scored throughput uses the scored tokens over the same wall interval. Each speedup uses the BF16 full arm in its own batch and repeat.

| Batch | Run | Arm | All tok/s | All × | Scored tok/s | Scored × | E[R] | Base ms | Draft ms | Verify ms | Bookkeeping ms | Correct / 60 | Truncated / 60 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | bf16_full | 874.6563 | 1.0000 | 807.8229 | 1.0000 | — | 9.0532 | — | — | — | 45 | 8 |
| 8 | 1 | bf16_sparse | 808.4750 | 0.9243 | 703.7741 | 0.8712 | 6.8016 | — | 5.4804 | 5.8191 | 16.7968 | 40 | 13 |
| 8 | 1 | w4_sparse | 890.1784 | 1.0177 | 731.8281 | 0.9059 | 6.3091 | — | 4.3559 | 4.5939 | 16.6102 | 43 | 12 |
| 8 | 1 | w4_full | 737.3582 | 0.8430 | 665.8029 | 0.8242 | 7.4561 | — | 7.3316 | 7.9939 | 13.5584 | 43 | 12 |
| 8 | 2 | bf16_full | 879.8221 | 1.0000 | 812.5939 | 1.0000 | — | 9.0080 | — | — | — | 45 | 8 |
| 8 | 2 | bf16_sparse | 816.8373 | 0.9284 | 725.3633 | 0.8927 | 6.7937 | — | 5.4350 | 5.8297 | 16.5558 | 43 | 12 |
| 8 | 2 | w4_sparse | 890.6503 | 1.0123 | 736.7866 | 0.9067 | 6.3057 | — | 4.3449 | 4.5875 | 16.6690 | 44 | 13 |
| 8 | 2 | w4_full | 731.0321 | 0.8309 | 660.0907 | 0.8123 | 7.4561 | — | 7.3814 | 7.9812 | 13.6717 | 43 | 12 |
| 16 | 1 | bf16_full | 1203.0295 | 1.0000 | 993.4456 | 1.0000 | — | 13.1310 | — | — | — | 41 | 13 |
| 16 | 1 | bf16_sparse | 1290.9829 | 1.0731 | 932.7890 | 0.9389 | 6.7661 | — | 6.1375 | 6.4926 | 27.1385 | 42 | 11 |
| 16 | 1 | w4_sparse | 1340.8428 | 1.1146 | 913.7731 | 0.9198 | 6.3418 | — | 5.1374 | 5.8981 | 27.4856 | 44 | 10 |
| 16 | 1 | w4_full | 960.1639 | 0.7981 | 702.0201 | 0.7067 | 7.4553 | — | 11.1055 | 12.1854 | 21.9226 | 42 | 12 |
| 16 | 2 | bf16_full | 1187.8253 | 1.0000 | 980.8901 | 1.0000 | — | 13.2876 | — | — | — | 41 | 13 |
| 16 | 2 | bf16_sparse | 1272.3506 | 1.0712 | 1008.2054 | 1.0278 | 6.8003 | — | 6.2897 | 6.4857 | 27.1661 | 42 | 9 |
| 16 | 2 | w4_sparse | 1380.1082 | 1.1619 | 1059.9445 | 1.0806 | 6.3100 | — | 5.0130 | 5.2740 | 26.4518 | 41 | 11 |
| 16 | 2 | w4_full | 966.5891 | 0.8137 | 706.7178 | 0.7205 | 7.4553 | — | 11.0565 | 12.1976 | 21.7308 | 42 | 12 |

The base, draft, verify and bookkeeping columns give mean host wall time per iteration of each phase. The folded bookkeeping interval includes any wait for outstanding VERIFY work. E[R] counts committed tokens per speculative request-round. Prefill and refill contribute to both throughput measures.

## Fixed-input sampler audit

| Arm | Batch | Logit rows | Accepted proposals | Corrections | Bonuses | Request-rounds |
|---|---:|---:|---:|---:|---:|---:|
| w4_sparse | 8 | 16971 | 3710 | 181 | 387 | 568 |
| w4_sparse | 16 | 18175 | 3836 | 190 | 402 | 592 |
| w4_full | 8 | 16453 | 3645 | 169 | 383 | 552 |
| w4_full | 16 | 18248 | 3837 | 194 | 398 | 592 |

Both samplers consumed identical live inputs with independent, identically seeded random streams at cap 64. These counts describe incremental sampler parity. Native emitted-path and target-law correctness retain the scope of their separate gates.

## Repeat ranges

| Batch | Arm | All-slot × range | Scored × range |
|---:|---|---:|---:|
| 8 | bf16_sparse | 0.924–0.928 | 0.871–0.893 |
| 8 | w4_sparse | 1.012–1.018 | 0.906–0.907 |
| 8 | w4_full | 0.831–0.843 | 0.812–0.824 |
| 16 | bf16_sparse | 1.071–1.073 | 0.939–1.028 |
| 16 | w4_sparse | 1.115–1.162 | 0.920–1.081 |
| 16 | w4_full | 0.798–0.814 | 0.707–0.720 |

## Worker-loss exclusions

The worker loss at 01:07:39 UTC on November 26 interrupted the real runs. The table retains eight arms completed before that loss and uses fresh runs after the original controllers drained for the other eight. Each JSON row records its source directory.

| Batch | Repeat | Arms retained before the loss | Arms measured after recovery |
|---:|---:|---|---|
| 8 | 1 | bf16_full, bf16_sparse | w4_sparse, w4_full |
| 8 | 2 | bf16_full, bf16_sparse, w4_sparse | w4_full |
| 16 | 1 | bf16_full, bf16_sparse, w4_sparse | w4_full |
| 16 | 2 | — | bf16_full, bf16_sparse, w4_sparse, w4_full |
