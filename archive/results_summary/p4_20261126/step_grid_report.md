# SparseSpec synthetic step speedups

All four arms ran at 29 of 39 requested geometries. The table gives the resource check for the remaining geometries.

Each speedup divides the mean CUDA-event time for a BF16 full target forward by the mean draft forward time in the same model, batch and initial context. Synthetic prompts share seeds and the full active batch stays resident. Each window follows 16 warmup output slots and ends when the fastest request adds at least 64 slots. These ratios describe model forwards only.

| Model | Batch | Context | Base ms | BF16 sparse × | W4 sparse × | W4 full × | Capacity status |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen/Qwen3-1.7B | 8 | 1024 | 5.1005 | 1.1065 | 1.5343 | 1.3212 | measured |
| Qwen/Qwen3-1.7B | 8 | 2048 | 5.7520 | 1.2489 | 1.7283 | 1.2949 | measured |
| Qwen/Qwen3-1.7B | 8 | 4096 | 7.1187 | 1.5311 | 2.1137 | 1.1978 | measured |
| Qwen/Qwen3-1.7B | 8 | 8192 | 9.6848 | 1.9373 | 2.5922 | 1.1406 | measured |
| Qwen/Qwen3-1.7B | 8 | 16384 | 14.8467 | 2.8292 | 3.7094 | 1.0863 | measured |
| Qwen/Qwen3-1.7B | 8 | 32768 | 25.3218 | 4.4578 | 5.6602 | 1.0581 | measured |
| Qwen/Qwen3-1.7B | 16 | 1024 | 6.0090 | 1.2034 | 1.5879 | 1.2325 | measured |
| Qwen/Qwen3-1.7B | 16 | 2048 | 7.2960 | 1.4627 | 1.9262 | 1.1844 | measured |
| Qwen/Qwen3-1.7B | 16 | 4096 | 9.9590 | 1.9524 | 2.5549 | 1.1189 | measured |
| Qwen/Qwen3-1.7B | 16 | 8192 | 15.3225 | 2.8516 | 3.6523 | 1.0938 | measured |
| Qwen/Qwen3-1.7B | 16 | 16384 | 26.0650 | 4.4251 | 5.5289 | 1.0411 | measured |
| Qwen/Qwen3-1.7B | 16 | 32768 | — | — | — | — | skipped_pool_capacity, 526272 slots required, pool 273776 |
| Qwen/Qwen3-1.7B | 32 | 1024 | 7.5462 | 1.4350 | 1.7802 | 1.1488 | measured |
| Qwen/Qwen3-1.7B | 32 | 2048 | 10.2267 | 1.9462 | 2.4168 | 1.1131 | measured |
| Qwen/Qwen3-1.7B | 32 | 4096 | 15.5925 | 2.8765 | 3.5279 | 1.0840 | measured |
| Qwen/Qwen3-1.7B | 32 | 8192 | 26.4248 | 4.3804 | 5.2494 | 1.0601 | measured |
| Qwen/Qwen3-1.7B | 32 | 16384 | — | — | — | — | skipped_pool_capacity, 528256 slots required, pool 273776 |
| Qwen/Qwen3-1.7B | 32 | 32768 | — | — | — | — | skipped_pool_capacity, 1052544 slots required, pool 273776 |
| Qwen/Qwen3-1.7B | 64 | 1024 | 10.4267 | 1.7221 | 1.7620 | 1.0033 | measured |
| Qwen/Qwen3-1.7B | 64 | 2048 | 15.4794 | 2.5618 | 2.6157 | 1.0068 | measured |
| Qwen/Qwen3-1.7B | 64 | 4096 | — | — | — | — | skipped_pool_capacity, 270080 slots required, pool 258986 |
| Qwen/Qwen3-1.7B | 64 | 8192 | — | — | — | — | skipped_pool_capacity, 532224 slots required, pool 258986 |
| Qwen/Qwen3-1.7B | 64 | 16384 | — | — | — | — | skipped_pool_capacity, 1056512 slots required, pool 258986 |
| Qwen/Qwen3-1.7B | 64 | 32768 | — | — | — | — | skipped_pool_capacity, 2105088 slots required, pool 258986 |
| Qwen/Qwen3-8B | 4 | 1024 | 13.7382 | 1.0203 | 2.0973 | 2.0132 | measured |
| Qwen/Qwen3-8B | 4 | 2048 | 14.1410 | 1.0501 | 2.1600 | 1.9523 | measured |
| Qwen/Qwen3-8B | 4 | 4096 | 14.8948 | 1.1036 | 2.2634 | 1.8630 | measured |
| Qwen/Qwen3-8B | 4 | 8192 | 16.6607 | 1.2251 | 2.4903 | 1.7125 | measured |
| Qwen/Qwen3-8B | 4 | 16384 | 19.8445 | 1.4143 | 2.7972 | 1.5349 | measured |
| Qwen/Qwen3-8B | 8 | 1024 | 14.2294 | 1.0439 | 2.1336 | 1.9421 | measured |
| Qwen/Qwen3-8B | 8 | 2048 | 14.9822 | 1.0996 | 2.2469 | 1.8560 | measured |
| Qwen/Qwen3-8B | 8 | 4096 | 16.7749 | 1.2257 | 2.4950 | 1.6779 | measured |
| Qwen/Qwen3-8B | 8 | 8192 | 20.0770 | 1.4207 | 2.8025 | 1.5146 | measured |
| Qwen/Qwen3-8B | 8 | 16384 | — | — | — | — | skipped_pool_capacity, 131968 slots required, pool 110040 |
| Qwen/Qwen3-8B | 16 | 1024 | 15.4800 | 1.0953 | 2.1088 | 1.7724 | measured |
| Qwen/Qwen3-8B | 16 | 2048 | 17.1334 | 1.2127 | 2.3371 | 1.6665 | measured |
| Qwen/Qwen3-8B | 16 | 4096 | 20.5564 | 1.4398 | 2.7477 | 1.4853 | measured |
| Qwen/Qwen3-8B | 16 | 8192 | — | — | — | — | skipped_pool_capacity, 132864 slots required, pool 110040 |
| Qwen/Qwen3-8B | 16 | 16384 | — | — | — | — | skipped_pool_capacity, 263936 slots required, pool 110040 |

The KV pool charges identical target weights, packed draft weights and reserve bytes to all four arms within a batch, including the BF16 controls. Each measured unit passed its local role, graph and cache checks. The standalone packed-weight and native-kernel gates retain their original tolerances. The accompanying JSON includes individual event counts, preflight capacity in tokens and per-arm device means.

The initial batch-8 grid attempt overlapped the worker-loss interval. All grid timings in this report come from fresh runs after the original controllers drained.

At 1.7B batch 64 the BF16 sparse preflight requested 334 MiB with 249 MiB free at context 1024. The single retry used memory fraction 0.94 for all four arms, leaving more space for the unchanged preflight while reducing KV capacity. All other batches used 0.98. The table and JSON use the matched retry plan for batch 64.
