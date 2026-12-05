# P2.7 implemented aligned W4 prototype

CPU implementation is present; GPU integration remains untested. The tested canonical module is
qspec/w4_draft.py. It is emitted verbatim into the real implementation patch
third_party_patches/sparsespec_aligned_w4_impl.patch, alongside small run.py/scheduler hooks.
The older P2.6 contract patch remains historical and must not be applied with the implementation.
No shared upstream files or queued P2.2/P2.5 producer sources are changed.

P2.8 adds model-specific planning and sharded Marlin checkpoints. For --model Qwen/Qwen3-8B,
the aligned defaults are k4,5GiB reserve and separate8B proof/output paths. See
[8B readiness](qwen3_8b_readiness.md) for fresh-directory commands, memory limits and the native
k8 score-tile rejection. The P2.8 Marlin worker/planner source update invalidates older dry-run plans.

The runner copies the small native serve tree into an output-local overlay, applies the checked
implementation there, and records original/overlay hashes. GPU children select that overlay through
PYTHONPATH; base source revision checks still refer to the untouched pinned checkout. Source changes
require a fresh output directory. Two controllers cannot own the same output.

Required proofs before planning or execution:

- Full P2.5 all-layer PASS and full_model_artifact=true; a layer0-only gate is insufficient.
  The loader checks plan/result/artifact identities, all layer hashes/headers, native QKV/gate-up
  order, dtype/layout, frozen tolerances, exact reconstruction flags and changed-input graph cases.
- The requested draft row count must be in the gate. Current default P2.5 rows include8/64/128/256/640;
  B16/32 require a fresh gate with those rows added through its existing --rows option.
- Matching native capacity-kernel reference PASS for512k/512k and verification stride k+1, model
  geometry and pinned source identities. Its plan/result hashes are frozen into the new plan.
- Live vLLM0.12/Torch/CUDA/SM80/binary identity must match the Marlin proof, even for BF16 controls.

There is no --allow-unvalidated path. Before proofs exist, the following prints only a description:

```sh
code/envs/hf/.venv/bin/python code/scripts/benchmark_aligned_w4.py --describe
```

Once full P2.5 and the native reference gate pass, Claude can submit one resumable command from
final_project (at most three GPU jobs in flight):

```sh
code/scripts/hqsub.sh P2_aligned_w4 hf 3 -- code/scripts/benchmark_aligned_w4.py --manifest results/P2/marlin_gate/marlin_manifest.json --native-gate results/P2/native_scaling_small/capacity_kernel_gate/result.json --batch 8 --contexts 2048,8192 --out results/P2/aligned_w4 --max-seconds 2700
```

This is six units: BF16 full, BF16 sparse and W4 sparse on each context. For a first one-cell run,
use `--contexts 2048` and a separate output directory. Identical commands resume completed units;
2700s legs stop before starting a new unit with less than five minutes left. Timeouts kill the
worker process group. Numerical/local integration failures stop with FAILED.json and logs.

Both sparse arms use aligned naive phases, graph+async, the same seeded prompts, greedy project
warping, budget.05/min128, EOS disabled and the same P2.2 measurement-window definition. After all
requests are prefilled and the fastest reaches32 output slots, measure until the fastest adds256
more; all requests stay active. Actual per-request deltas/context ranges are saved. Model load,
view construction, graph capture, integration checks and warmup are excluded. This is synthetic
timing, not reasoning acceptance or quality.

PackedDraftLinear uses only preloaded gated W4 tensors, persistent workspace/outputs and the
uint4b8/BF16/full-K/FP32-reduction/no-atomic ABI. No repacking, activation/KV quantization or silent
BF16 fallback occurs in forward. An injectable CPU reference decoder exists only for tests; the
production constructor always creates the gated CUDA backend. Unknown rows/dtypes/devices reject.

The target and draft have separate root/block/attention/MLP containers and registries. Shared
embedding/head/norm tensors and one BF16 target-history KVPool remain. Only four draft projection
modules are replaced. Before/after construction, capture and the measured run, target parameter
identities and bytes must match. Paired arm reports also require the same target content digest.
Mixed target/draft weight roles or stale registration reject; STALL has no query rows.

Target graph banks are exactly {B,B*(k+1),prefill_query_cap}, draft bank {B}, in both KV metadata
phases. BF16 sparse uses a detached no-quant view with these same banks. BF16 full uses the same
target bank policy. This reruns controls for the72-query bank change rather than comparing them
to older padded128-query results. There is no role toggle on an already captured weight graph.

All three arms use the same KV pool charge: conservative target storage including an untied head,
full packed weight bytes even in controls, and an explicit4GiB default reserve. The helper checks
a minimum for512k metadata, request probabilities/selection, sampler logits, wrappers, graphs and
remaining headroom; larger batches may require a larger reserve. After capture at least1GiB must
remain free. These are checked planning/runtime guards, not a proof that every grid cell fits.

Before each timing window, a local GPU integration smoke runs NORMAL/DRAFT/VERIFY on both metadata
phases with seeded finite small KV histories. Graph outputs and overwritten suffixes must match
their role's eager path (relativeL2<=.01 and elementwise .02relative+.02RMS). Older prefix pages must
be byte-identical; target verification must replace a NaN-poisoned suffix. Shared KV/weight role and
fresh graph-input behavior are exercised. Failure prevents publishing a measured integration unit.

The scheduler retains native stream barriers and a single shared KV-phase flip. Measurement adds
no per-iteration CUDA synchronization. The frozen P2.2 worker records model events/loop states;
the new worker additionally saves raw verifier outputs, per-request committed intervals and cache
lengths. Every rollback and pending-token invariant is checked. The selected window ledger must
match endpoint output slots and saved acceptance exactly. STALL-only loops count in the denominator;
the steady request-cycle approximation uses k+2. Nested model events are never added to loop walls.

Raw core output first lands in a nested staging directory. The outer result.json is written only
after local gates and postchecks, so a killed/failed postcheck cannot be resumed as a valid unit.
Pool/index-infeasible cells remain explicit skips. Reports contain observed output rates versus
BF16 full and BF16 sparse; no minimum speedup is a gate and no confidence interval is fabricated.

CPU gates cover manifest rejection, quantized layout/rows, registry/alias/byte protection, mixed/stale
roles, bitwise BF16 no-quant controls, overlay identity, matched planning, missing-proof CLI failure
and raw report arithmetic. GPU checks remain unexecuted until resources and proofs exist. The local
smoke is not a full emitted-path/accept-reject/EOS/cap/target-law certificate. Existing native strict
correctness FAIL remains explicit; no exactness or speedup claim follows from this implementation.
