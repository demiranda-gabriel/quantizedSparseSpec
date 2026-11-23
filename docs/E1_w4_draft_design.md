# E1: W4 draft weights inside SparseSpec — design and effort estimate

Design only, 2026-11-23. No engine changes, packing, installation, model loading or GPU work performed.
Implementation is deferred until the Tuesday decision. SparseSpec pin:
`5c9616c9af109ecec0fdf193221d3f5be6f05922`; custom FlashInfer pin:
`fd1c44a4f76431e019f796ba561c786edf5e8e7f`.

## Recommendation

E1 is feasible as a Phase 2 engineering project. Start with Qwen3-1.7B, TP1, the existing symmetric
GPTQ W4 g128 artifact, BF16 activations/cache, and the installed vLLM Marlin kernel. Retain the BF16
target weights and add only packed draft transformer matrices. Share the unquantized embedding, norms
and lm_head. Do not load a second complete HF model or dequantize weights on every forward.

There are two materially different deliverables:

- **Component prototype:** synchronized pure draft/verify phases, with W4/sparse draft graphs and BF16
  verification graphs. Estimated **13–24 engineer-hours** including graph and cache gates. It can measure
  combined draft/round cost in that stated geometry, not native mixed-scheduler production throughput.
- **Native scheduler integration:** preserve greedy mixed phases and async execution, routing each
  token row to the correct weight copy within every projection. Estimated **29–54 engineer-hours total**,
  before optional matched quant-only controls, an 8B checkpoint, or tensor parallelism.

Do not implement either before the Tuesday decision. The corrected graph/async job5852 now has two greedy full/Pillar pairs saved, including Pillar async
execution, with100% measured query-token graph capture. Observed Pillar/full workload ratios are.673/.610;
the sampled cohort and full native correctness gate remain pending. These partial results supersede
job5843's full-path serialization failure. Use it to judge whether the native A100 execution
path is healthy and how much timing uncertainty remains. A sparse-only slowdown alone does not prove
W4 cannot help, but the present evidence does not justify a rushed engine integration.

## Source findings that constrain the design

`third_party/SparseSpec/serve/model/model.py` merges Q/K/V into `wqkv`, and gate/up into `w12`; a block
then has four expensive linear calls: `wqkv`, `o_proj`, `w12`, `down_proj`. `Transformer.forward` consumes
flattened query tokens. `SpecScheduler.prepare_forward_inputs` can place NORMAL, DRAFT and VERIFY
requests in the **same forward**. Attention already distinguishes request types; the linear layers do not.
Consequently a process-wide "draft weights on/off" switch is wrong for the native greedy scheduler:
it would either quantize target verification or leave part of the draft unquantized.

`code/envs/sparsespec` already contains torch 2.9.0, Triton 3.5.0 and vLLM 0.12.0, including
`vllm/_C.abi3.so` and Marlin repack/GEMM wrappers. These were inspected as files; their low-level ABI and
graph use inside this custom-FlashInfer environment still need a compute-node smoke test. Keep direct
environment Python execution; do not uv-sync away the installed custom FlashInfer.

The current W4 artifact is **compressed-tensors**, not a directly loadable Marlin memory layout:
`models/Qwen3-1.7B/gptq-w4g128/packed`. Its config says symmetric/group128/static activation ordering;
header inspection shows int32 `weight_packed`, BF16 `weight_scale`, and no group-order tensor among the
first-layer weights. Preserve the approved artifact and record a conversion manifest/hash. Its existing
`config_qspec.json` records original model revision as `unknown`; the conversion must report that fact,
not invent stronger provenance. No recalibration or new quantizer is needed for the 1.7B design.

## Weight representation and GEMM route

Use a small dual-weight linear adapter at the four merged projections per block:
BF16 target parameter plus draft packed-int4 data, BF16 group scales, any required format metadata,
and persistent kernel workspace. Quantize no activations and no KV values. Norm weights, Q/K RMSNorm,
RoPE and bias handling retain their approved BF16 behavior. Existing Qwen3 checkpoints have no attention
bias; keep an explicit bias contract rather than silently dropping it for future models.

Recommended conversion sequence:

1. Read the existing packed logical Q/K/V and gate/up weights and scales. Validate signed/biased nibble
   encoding, input-axis groups, activation ordering and dimensions against its compressed-tensors config.
   Do not reinterpret compressed-tensors bytes as GPTQ/Marlin bytes.
2. Form logical fused outputs in native order: `[Q,K,V]` and `[gate,up]`. Preserve each original output
   channel's input-axis group scales. Repack the fused logical matrix into Marlin layout; do not blindly
   concatenate independently Marlin-permuted tensors. Preserve `o_proj` and `down_proj` layouts similarly.
3. Follow the installed compressed-tensors WNA16 → `MarlinLinearKernel.process_weights_after_loading`
   path's layout transformations, scale permutation and empty/group-index conventions. Reuse those helpers
   where practical; a thin adapter avoids instantiating another vLLM engine/cache. Save a versioned repacked
   artifact so timed execution performs no conversion or module discovery.
4. Call the installed `vllm._custom_ops.gptq_marlin_gemm`/`apply_gptq_marlin_linear` interface with BF16
   inputs/output, symmetric `uint4b8`, group128, full K at TP1, no runtime asymmetric zero point, and the
   helper's FP32-reduction setting. Preallocate workspace/output buffers as supported before graph capture.
   BF16 atomic-add reduction is disabled on SM8x by the installed helper; do not override that guard.

The installed API is version-specific: GEMM takes activation/output, packed weights, scales, optional
zero/group/permutation tensors, workspace, scalar type and M/N/K. Its Marlin source requires SM80+,
N divisible by64 and K by128; group128 is supported. GPTQMarlin advertises both FP16 and BF16 activations.
Check each fused matrix rather than relying only on the generic model name.

| Model | `wqkv` logical [N,K] | `o_proj` | `w12` | `down_proj` |
|---|---|---|---|---|
| 1.7B | [4096,2048] | [2048,2048] | [12288,2048] | [2048,6144] |
| 8B | [6144,4096] | [4096,4096] | [24576,4096] | [4096,12288] |

All these TP1 shapes satisfy the installed Marlin alignment/group constraints. Actual kernel parity,
performance and graph capture remain untested for the proposed adapter.

| Alternative | Assessment for this E1 |
|---|---|
| vLLM Marlin W4A16 | First choice: already installed, SM80, BF16/group128 route; C2 also supplies project-level Marlin timing evidence, not a native E1 ABI test. |
| vLLM GPTQ/ExLlama | Installed fallback wrapper, but its inspected mixed-precision kernel accepts FP16 activations only. BF16↔FP16 conversion changes draft arithmetic and adds cost; requires a separately measured/graded variant. |
| Original standalone Marlin | Official project targets FP16×INT4 on Ampere+, with offline packing. Not the preferred BF16 drop-in; adds packaging/build and arithmetic differences. |
| Machete / CUTLASS W4A8 | Installed Machete requires SM90; the inspected CUTLASS route also requires SM90 and changes activation precision. Not our A100 W4A16 route. |
| BitBLAS / torchao / bitsandbytes | No matching standalone package was found in this environment inspection. BitBLAS's wrapper requires its optional package. Avoid a new compiler/runtime dependency for the first milestone. |
| Triton dequant+BF16 GEMM | Can provide a correctness reference using existing tools; full-weight materialization loses the intended weight-bandwidth advantage. A new fused int4 kernel is a separate project, not a quick fallback. |

Primary external context: [original Marlin project](https://github.com/IST-DASLab/marlin). The installed
vLLM 0.12 implementation, not the legacy project's advertised speedup or dtype assumptions, governs this design.

## Phase selection, graphs and async scheduling

**First milestone: pure phases.** Reuse the component profiler's equal-length prefixes, bulk initial
oracle admission and naive scheduling. Every active query row is either draft or target. Route only
DRAFT through packed weights; NORMAL/prefill and VERIFY use BF16. Keep separate graph families keyed by
role, token bucket and the existing KV metadata phase (0/1). Capture each role deliberately with that
role's weights and valid metadata; the current capture routine constructs NORMAL-only dummy requests.
Changing a Python boolean after capture cannot switch an already captured graph's weight pointers.
If heterogeneous prefill, early terminal/dropout or a mixed phase appears, handle it explicitly or
exclude it from this component experiment; never silently select one weight copy for a mixed batch.

**Second milestone: preserve native mixed phases.** Build a token-row map from CPU `token_indptr` and
per-request status before forward. DRAFT rows use W4; NORMAL and VERIFY rows use BF16; STALL has no query
rows. Weight role and attention role must be separate metadata so a later quant-only draft can use dense
attention while retaining W4 weights. At each of the four projections, gather the two row groups, run
one W4 GEMM and one BF16 GEMM when nonempty, then scatter back into original query order before shared
attention/residual operations. Preserve row ordering, output dtype and every proposal's q distribution.
The extra gathers/scatters, two launches and smaller GEMM batches are measured overhead, not free routing.

Graph keys must additionally account for static quantized/dense row counts or their declared padded
capacities. Update persistent routing indices and masks outside capture; use fixed shapes in replay.
Do not use Python branching on device values, `.item()` or dynamic `nonzero` inside capture. Initialize
padding safely, preserve native clipping and make padded rows unable to write live KV. The existing
hardcoded 12 token banks × two phases already consume graph memory; multiplying them by roles or count
partitions needs a measured capture budget and eager fallback. Do not capture every possible partition.
A pure-phase graph is not a substitute for the mixed verifier's BF16 row routing.

Async requires routing buffers tied to the correct metadata phase and previous/current request mapping
through VERIFY→STALL. A stream/event must order draft/verify KV writes and graph replays. Marlin scratch
must be persistent and isolated per potentially concurrent use (or shared only with a proved single-stream
serialization invariant). Metadata preparation must not overwrite a map still used by the other phase.
Do not swap `.weight.data`, move tensors or repack between replays. Initial scope is TP1; TP adds logical
sharding before repacking, group-boundary checks and rank-consistent row maps, not slicing Marlin bytes.

## Cache and exactness contract

There is one target-history cache, stored in BF16. W4 changes weights, not cache precision. At a round
boundary, target KV covers all committed tokens except the final pending token. DRAFT may append/overwrite
only the pending token and its in-round proposal suffix. Every older committed KV entry remains dense
target KV; sparse attention selects from that history plus the draft's own temporary in-round KV.

Before target probabilities are used, VERIFY recomputes `[pending, proposal_1,...,proposal_k]` with BF16
weights and full target attention at every layer. Its writes overwrite the temporary W4/sparse suffix.
On rejection, retract rejected target/proposal entries and all stale draft state. Accepted tokens retain
**verification-produced BF16 KV**, never draft KV. The correction/bonus token stays pending, with no extra
repair forward charged. Native in-place suffix overwrite can implement this contract; an independent
full draft-history cache is unnecessary. A tagged/generation-marked scratch suffix is a possible debug
implementation, but its copies/memory must then be charged rather than hidden.

Use actual W4-kernel warped draft probabilities q, not reconstructed-model approximations to q. Keep
identical temperature/top-k/top-p definitions for target p and draft q, with the existing accept/residual/
bonus algorithm. Quantization may change proposals and acceptance arbitrarily; correctness relies on
BF16 p, actual q and valid target cache, not matching the draft's own target accuracy. Early EOS, cap,
first rejection and all-accepted paths need explicit handling. Rebuild selection state from the correct
verification metadata after accepted/retracted suffixes.

The current native strict greedy gate already FAILs (all first forks tie-sensitive; broader cache/path
correctness remains uncertified). E1 must not inherit a fictitious native exactness PASS. A native E1
GO needs the agreed full correctness gate, including a predeclared tie policy and conditional replay
where appropriate. The existing HF sampler provides a semantic oracle, not proof that new native row
routing or quantized cache writes are correct.

Proposed staged tests, only after implementation is authorized:

- Exact integer-code/scale/shape reconstruction of all fused matrices versus the existing artifact;
  pack→unpack checks catch nibble, transpose, group and gate/up-order errors. Test every distinct model
  shape and small M, including empty/padded row partitions. Compare Marlin outputs with the same
  dequantized matrix using predeclared dtype-appropriate tolerances; do not assume bitwise GEMM equality.
- BF16/no-quant adapter is a no-op; all target-only and VERIFY rows use original weights. Mixed-row outputs
  agree with isolated role forwards under the same layouts/tolerances, including request reordering and
  different Q lengths. With W4 disabled and full attention, compare target conditionals to the native base.
- Poison the temporary draft suffix; verification must replace it with BF16 KV. Snapshot old committed
  pages before/after drafting and verify they are unchanged. Check rejection at1 andk, all-accepted,
  k1, EOS and cap; cache length remains committed-token count minus1 at every boundary.
- Replay after changing role masks and metadata phase to catch stale captured pointers. Exercise
  VERIFY/STALL, arrivals, dropout, padding, workspace reuse, async stream ordering and resume. Verify
  target p on the actually emitted path; a first tie does not waive later conditional checks.
- Pair full target, BF16 sparse draft and W4+sparse draft with the same engine/flags/sampler/cohort;
  measure total rounds, actual R, c/v/o, switching/routing cost and graph coverage. A matched W4-only
  native speculative control requires a full-attention draft mode: `kv_cache=full` currently selects
  BaseScheduler, and `budget=1` is not a general long-context substitute because selected-KV storage is
  limited. Budget an explicit dense-draft attention adapter if comparing both single drafts natively.

## Memory budget on a nominal 40 GiB A100

Planning estimates, not measured allocations. For BFloat16 KV, bytes per token =
`2(K,V) * 2(bytes) * layers * KV_heads * head_dim`. Group128 packed block matrices cost approximately
`0.5 + 2/128 = 0.515625` bytes/weight (int4 plus BF16 scales), before padding/workspace. Embedding,
norms and lm_head remain BF16 and are shared with the draft, rather than duplicated per model copy.

1.7B geometry is the locally pinned config. 8B uses layers36, hidden4096, intermediate12288, KVheads8,
head_dim128 and untied embedding/head from the official [Qwen3-8B config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json).
That external config is design input, not an already downloaded/pinned/calibrated 8B checkpoint.

| Resident item | Qwen3-1.7B | Qwen3-8B |
|---|---:|---:|
| BF16 target weights, assuming true configured sharing | 3.205 GiB | 15.256 GiB |
| Incremental packed block weights + scales | 0.677 GiB | 3.335 GiB |
| Target + packed draft weights, configured-sharing ideal | 3.882 GiB | 18.592 GiB |
| BF16 target KV per token, all layers | 112 KiB | 144 KiB |
| Target KV at batch8, L8192 | 7 GiB | 9 GiB |
| Target KV at batch8, L16384 | 14 GiB | 18 GiB |

**Conservative current-loader allowance:** local 1.7B checkpoint headers contain a 3.205 GiB tensor
payload plus a separate 0.580 GiB lm_head shard despite `tie_word_embeddings=true`. The native loader
uses `load_state_dict(assign=True)` then device conversion without explicit post-load retying. Budget
**3.784 GiB target / 4.461 GiB target+packed** until actual GPU storage aliasing is verified. Do not retie
merely because the config says tied: a read-only chunked comparison has now established that the two stored BF16 tensors are byte-identical
(622,329,856 bytes), but post-load GPU storage aliasing and preservation of target logits must still be checked. This is a source/header-based conservative allowance, not
an observed GPU pointer measurement. Avoid loading another copy of the packed checkpoint's BF16 embedding.

The 1.7B artifact header directly confirms 0.65625 GiB packed block payload +0.0205078125 GiB scales.
At b8/L16k, conservative weights+KV are about18.46 GiB; adding an illustrative4 GiB for graphs, buffers,
activations and kernels gives22.46 GiB. This looks practical for TP1, subject to measured peaks.
For8B, weights+KV are36.59 GiB; with the same illustrative4 GiB reserve they become40.59 GiB, already
beyond a nominal40 GiB card. Real usable capacity is lower and extra graph families may need more reserve.
8B b8/L8k or b4/L16k is about27.59 GiB before reserve; TP2 is a separate possible path, not initial scope.

Change future capacity planning before adding weights: `serve/run.py` currently budgets using nominal
model-name element counts (1.7e9/8e9), not actual unique resident storages, and does not include the new
packed copy. Allocate/pin target and packed weights, account for persistent workspaces/graphs, then size
KV from measured remaining capacity plus a conservative reserve. Include temporary repack/loader peaks;
stream conversion by layer and release staging buffers before final KV allocation. A second reconstructed
BF16 draft would cost gigabytes more and would not demonstrate packed-weight timing.

Memory capacity is separate from native index bounds. Eight synchronized cold16k requests already exceed
Pillar's128k flattened draft-index buffer before the first verification; W4 does not fix that. Reuse a
supported context/schedule or separately validate a buffer change. Keep the256k verify/score and selected-
KV limits in the ledger too. Cache reuse does not remove the full dense target-history storage requirement.

Keeping lm_head BF16 also limits performance: a rough weight-traffic-only calculation gives about2.55x
(1.7B) or3.14x(8B) reduction for block matrices plus the full BF16 head, before attention, launches,
routing or cache traffic. These are arithmetic estimates, not attainable end-to-end speedup bounds.
Do not multiply the entire draft step by an advertised4x int4 GEMM speedup.

## Effort, risks and decision rule

Estimates are active engineer-hours after authorization, assuming the installed kernel ABI works and
1.7B artifacts stay usable. They exclude queue wait and are not promises for Tuesday.

| Work package | Hours |
|---|---:|
| Kernel ABI/shape smoke, packed artifact conversion, numerical references | 3–6 |
| Pure-phase dual-weight adapter, target-history suffix contract, capacity accounting | 4–7 |
| Separate pure draft/verify graphs and persistent scratch | 3–5 |
| Pure-phase correctness gates and paired component/round measurements | 3–6 |
| **Pure-phase component milestone** | **13–24 total** |
| Mixed row routing, gather/scatter and bounded graph partition keys | +6–12 |
| Async/STALL mapping, cache/routing race tests and graph-memory fixes | +6–10 |
| Native mixed-workload end-to-end gates and paired benchmarks | +4–8 |
| **Native mixed-scheduler integration** | **29–54 total** |

An initial eager model/component result could arrive in9–16 hours, without the full graph milestone.
A matched long-context W4-only native speculative control adds roughly4–8 hours. An 8B checkpoint/
quantization/capacity extension adds roughly6–12 hours; TP adds another8–16 hours and changes validation
scope. Rough GPU occupancy is2–4 hours for the pure milestone and another3–6 for full mixed/async gates,
with large uncertainty and unbounded allocation delay. Kernel ABI/layout surprises can add12–24 hours;
if a new fused kernel is needed, stop and replan rather than calling that an E1 adapter task.

Largest risk: routing/graph/cache integration consumes the deadline while its per-layer split GEMMs,
gathers and extra launch cost erase the W4 savings. Other risks are BF16 Marlin performance on SM80,
checkpoint layout/provenance mistakes, insufficient graph/KV memory (especially8B), and native correctness
still lacking a complete path gate.

Use the graph/async result conditionally:

1. If5843 cannot run reliably or graph coverage is poor, first resolve that bounded execution issue;
   do not add packed-weight and cache-routing changes to an already failing baseline.
2. If it runs, measure both arms' target and draft costs under those flags. Obtain actual combined R
   from online rounds, not offline overlap. E1 is worth the pure milestone only if the remaining
   uncertainty is plausibly decision-changing and measured projection opportunities survive head,
   attention and routing cost. Native sparseS need not already exceed1, but neither can W4 be assumed
   to rescue it.
3. For a target speedup s, the required combined draft ratio is
   `c_combined < (E[R_combined]/s - v - o)/k`, with all costs normalized to the same native target step.
   As an illustrative eager1k scenario only, k8, R6.5, v1.05, o.40 require c<.631 for s1 and c<.360
   for s1.5, versus current c about1.24. R may change with W4; graph/async also change the cost baseline.
   Recompute rather than transporting these numbers across regimes or engines.
4. Proceed to the expensive mixed/async implementation only after the pure milestone demonstrates
   enough margin to cover measured routing/switch costs and uncertainty, and a correctness path is
   agreed. Compare against the better single draft; combined beating only plain decoding is insufficient.

For Tuesday, retain the HF acceptance/exact-sampler evidence and explicitly scoped component ledger;
E1 remains a conditional Phase2 plan, not an already measured combined engine or an automatic GO claim.
