# P2.3 — Conditional W4 path and engine recommendation

**Recommendation: extend native SparseSpec in two stages if P2.2 demonstrates useful sparse savings.
Start with aligned phases; keep a new general engine outside the immediate plan.** This is design
only. P2.2 has CPU validation and ready commands but no GPU results yet, so the condition is unresolved.

The cheapest credible W4 prototype reuses the existing target model, paged KV pool, sparse kernels,
rejection sampler and aligned scheduler. Repack the existing symmetric GPTQ W4g128 artifact into
the installed vLLM Marlin BF16 format, merging Q/K/V and gate/up logically before packing. Add a W4
view of the four block projections; share embeddings, norms and the BF16 output head. Use W4 only
for pure DRAFT forwards and BF16 for prefill/VERIFY. Separate role-specific graph runners must share
the same target-history KV pool and honor its metadata phase; a global toggle on the existing graph
does not switch already-captured kernels. Preserve async STALL costs rather than hiding them.

This restricted prototype avoids gathering/scattering mixed rows and makes the quantized suffix
contract reviewable: old committed history stays BF16 target KV; draft KV exists only in the pending
suffix; BF16 verification recomputes every suffix layer, overwrites accepted KV and retracts rejects.
Use the actual kernel's warped q in rejection. No independent draft cache, reconstructed-weight
emulation or native budget=1 shortcut can stand in for this experiment.

Before integration, gate the Marlin ABI and fused-matrix repacking on the allocated A100. Budget
the extra packed weights (.677GiB at1.7B, about3.335GiB at8B), scratch/graph families and index variant
against measured storage, not native nominal parameter counts. The13–24 active engineer-hour
component estimate in E1_w4_draft_design.md remains reasonable; GPU validation/queues are additional.
Mixed native/async routing still brings the total estimate to29–54 hours. P2 does not make that
second stage a one-day task.

First compare BF16 full, BF16 sparse, W4 dense self-draft and W4 sparse self-draft on matching
batch/context/phase layouts, with exactness gates and actual output rates. Dense W4 self-drafting
needs an explicit dense-history draft path; FullCachePtr lacks the speculative selection API and
Pillar budget=1 is limited by selected-index storage. Account for that control work separately.
Proceed to mixed routing only if the aligned prototype clears correctness and gives a credible
cost margin after verification, sampling, padding and STALL. Larger models are conditional on
8B memory/timing results, not a substitute for diagnosing the1.7B engine.

If P2.2 finds cheap GPU draft forwards but slow whole loops, first reduce the measured server
bottleneck. The current scheduler rebuilds/copies full-history metadata and has stream barriers;
classify their cost before replacing them. A restricted fixed-batch loop can reuse native model,
attention and rejection primitives with persistent metadata, omitting admission/offloading. That
is a bounded follow-up to the benchmark, not an implementation already started here.

A general lean engine would additionally need correct paged allocation, target/draft rollback,
score selection, role graphs, sampling, async transitions and capacity handling. HF eager code does
not remove launch overhead, and a vLLM port requires a new attention/cache integration; pinned0.12
does not provide ordinary draft-model speculation as a ready route. Both would duplicate validation
work and are less predictable than extending the existing native primitives. Choose a new engine
only after measured overhead shows a specific native restriction cannot be fixed locally.
