# Qwen3-8B held-state probability audit

Batch 8, stride 4, BF16 target and KV, and W4 draft weights. Each sampled VERIFY call supplies 40 probability rows from eight requests and five query positions. Both NORMAL comparisons use the same target weights, token IDs and causal KV pages as that VERIFY call. NORMAL(5) processes the five positions together. NORMAL(1) processes each position individually on the VERIFY-built cache.

| Cap | Draft | VERIFY steps | Comparison | Rows | Bitwise matches | Differing | Differing fraction | Mean TV | Largest TV |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | W4 sparse 20% | 32 | NORMAL(5) | 1280 | 1280 | 0 | 0.000000 | 0.000000000 | 0.000000000 |
| 4096 | W4 sparse 20% | 32 | NORMAL(1) | 1280 | 1132 | 148 | 0.115625 | 0.005789258 | 0.174614251 |
| 4096 | W4 full | 32 | NORMAL(5) | 1280 | 1280 | 0 | 0.000000 | 0.000000000 | 0.000000000 |
| 4096 | W4 full | 32 | NORMAL(1) | 1280 | 1141 | 139 | 0.108594 | 0.004599657 | 0.110451411 |
| 4096 | W4 sparse 5% | 32 | NORMAL(5) | 1280 | 1280 | 0 | 0.000000 | 0.000000000 | 0.000000000 |
| 4096 | W4 sparse 5% | 32 | NORMAL(1) | 1280 | 1130 | 150 | 0.117188 | 0.005387365 | 0.197059810 |

Matches compare the full warped FP32 sampling distribution bitwise. TV is half the sum of the absolute probability differences over the vocabulary, including rows with zero difference. Counts and TV were recomputed from saved probability supports.

Each cap and arm sampled the first eight distinct live VERIFY steps in each of four source-derived median-prefix quartiles. The diagnostic used staged rows, the parallel CDF and folded STALL. It captured VERIFY before folded STALL consumed its output and checked the held KV byte-for-byte after restoring the query suffix. The raw logits and probability supports were saved for all 32 steps. The first step also has a reconstructible KV journal. Each cap and arm had a 19 GB limit including scratch.

| Cap | Draft | Sampled prefix range | Distinct request IDs | KV buffer phases | Stored GB |
|---:|---|---|---:|---|---:|
| 4096 | W4 sparse 20% | 71–2586 | 8 | 0 | 0.9595 |
| 4096 | W4 full | 71–2660 | 8 | 0 | 0.9600 |
| 4096 | W4 sparse 5% | 71–2708 | 8 | 0 | 0.9599 |

These comparisons describe target execution on sampled live VERIFY-built states. Rows within a step are correlated. The sample does not certify trajectory replay, a rebuilt NORMAL-only cache, Hugging Face equivalence or end-to-end generation exactness.
