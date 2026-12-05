# The 4-bit full-attention draft (`w4_full`) and the loop-overhead optimizations

Both were added last (25 November 2026) to the Qwen3-8B real-prompt benchmark
(`scripts/benchmark_real_8b.py`, worker `scripts/real_8b_worker.py`).

## `w4_full`: 4-bit weights without sparse attention

SparseSpec has no draft that uses full attention, so the 4-bit weights could not be separated from
sparse attention. `qspec/full_draft_cache.py` adds that mode without touching upstream: inside the
worker process it replaces four methods of the engine's `PillarCachePtr` class so that DRAFT rows
address the whole cached context (the same tag-0 full-attention path that NORMAL and VERIFY rows use)
and no sparse selection is computed. The 4-bit weights are routed exactly as for `w4_sparse`
(`qspec/w4_draft.py`). Arms are chosen with `--arms` (comma list); `W4_DRAFT_ARMS` in
`qspec/real_modes_sampling.py` lists the arms that use packed weights. `qspec/w4_preflight.py` checks
the integration on the allocated GPU before timing. CPU tests: `tests/test_full_draft_cache.py`.

The same change added `--budget-ratio` and `--min-budget`, the share of its context a sparse draft
attends to (default 0.05, at least 128 tokens). The planner refuses a budget that would exceed the
engine's 6,144-token selection buffer.

## Loop-overhead optimizations (flags `--stage-rows --parallel-cdf --fold-stall`)

A profile of the original loop showed about 3 ms of each 18 ms base step outside the model, mostly in
sampling. Three independent switches, all applied to the base model's loop as well:

| Flag | What it does | Code |
|---|---|---|
| `--stage-rows` | Prepares the sampler's row indices ahead of time, removing a blocking host-to-GPU copy from the critical path. | `qspec/overhead_rows.py` |
| `--parallel-cdf` | Draws the batch of tokens with one parallel cumulative sum over the post-nucleus rows, in the original token order and in 64-bit floats, so the draw is identical to the sequential one. | `qspec/overhead_cdf.py` |
| `--fold-stall` | Completes the bookkeeping iteration inside verification. No measurable gain by itself. | `qspec/real_modes.py` |

Exactness evidence: `scripts/audit_overhead_live.py` runs the original sampler beside the optimized one
on identical live inputs with independent seeded random streams and requires identical proposals,
corrections and bonus tokens (1,736 request-rounds for `w4_sparse`, 1,752 for `w4_full`, batches 8 and
16); `scripts/check_overhead_cdf.py` is the standalone GPU parity test of the cumulative sum; CPU tests
are `tests/test_overhead_*.py`. Measured effect and the full before/after tables:
`results_summary/optimized_engine/overhead_report.md` and `integrated_report.md`.
