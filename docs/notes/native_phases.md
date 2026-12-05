# D2 native per-phase profile

This companion profiler leaves the existing D2 correctness worker/plan unchanged. D1 must pass;
D2 correctness remains a separate gate. CPU preflight (no model/framework import):

```bash
code/envs/hf/.venv/bin/python code/scripts/profile_sparsespec.py --dry-run --out results/D/phases_preflight
```

Ready GPU command from final_project (Claude submits):

```bash
code/scripts/hqsub.sh D2_phases hf 3 -- code/scripts/profile_sparsespec.py --out results/D/phases --max-seconds 2700
```

The controller launches the SparseSpec environment Python directly, retaining the custom FlashInfer
installation; no uv sync. It checks D1 PASS, the pinned native sources and cached model revision.
The source must be a completed canonical BF16 pilot. It joins newline-committed token/record pairs,
selects the same eight longest-eligible problem prefixes across regimes, and constructs exact
1024/4096/8192/16384-token inputs. Current pilot has eight eligible prefixes at16384. Full and
Pillar modes receive identical inputs. Batch1 uses the first of those eight; batch8 uses all eight.
Default16 units =2 batch sizes x4 contexts x2 modes. Each warms32 tokens then measures512 new tokens.
Override --contexts (e.g.15000) if terminal dropout leaves too few full-batch late-context cycles.

No native source is edited. Both modes use BF16, TP1, eager execution, oracle admission and native
`naive` phase scheduling to synchronize equal-length inputs. Both use the same .6/top20/.95 PyTorch
warper/exponential-race sampler as D2's approved adapter. This is a synchronized component profile,
not default-greedy scheduler throughput, CUDA-graph performance, or combined-W4 engine cost.

## Timing partition

Every iteration has a disjoint synchronized wall span. Parent scopes additionally time metadata
preparation, input registration, model forward, sampling and request update. Nested CUDA event spans
time native score rematerialization, Top-K selection and rejection kernels; they are diagnostic
subsets of their parents. No nested span is added to the inclusive parent in the cost ledger.
CPU/GPU serialization and instrumentation overhead are included; no unmeasured subtraction is made.

After removing startup/mixed/partial-batch/terminal rounds, a complete sparse cycle has exactlyk
pure draft iterations plus one pure verification iteration, withk actual proposals per request.
Within each actual256-token context band, require at least20 baseline full-cache target steps and
20 valid sparse cycles at the same observed batch. Cycles spanning bands are excluded explicitly.
Recorded ranges disclose remaining in-band context drift; these are observed bands, not exact-L
zero-drift microbenchmarks. Early EOS, native post-terminal work and first/staggered cold rounds
cannot enter the matched ledger. Inadequate coverage is `insufficient_valid_samples`, never zeros.

With T = mean full-cache target iteration wall time in that band:

- c = mean total draft-iteration wall time per cycle / (k*T).
- v = mean verification MODEL-forward wall time / T, **including native score work**.
- o = all remaining verification-iteration wall time / T (metadata, sampler, rejection, selection,
  repair, host work, synchronization and loop remainder).

Thus k*c+v+o equals measured cycle wall/T. The score/selection device times are displayed per cycle
but must not be added again. Sampling during draft steps is already in c; verification sampling
is already in o. Output includes p10/median/p90, valid counts, rejection reasons and the identity
residual. No statistical equivalence or cost-uncertainty claim follows from these repetition spreads.
A native sparse serialized S uses measured R/cycle in this same band and baseline; it cannot replace
the combined-W4 ledger, prove production overlap, or establish GO. Engine correctness must also pass.

## Resume and artifacts

`plan.json` freezes exact prompt IDs, source/config hashes, policies and profiler implementations.
Each fresh process writes one atomic `<unit>/result.json`; completed units are retained. `--unit
b8_L16384_pillar` selects a unit for a smaller job without changing the plan. A45-minute controller
budget terminates an unfinished worker group and writes PAUSED.json; repeat the exact command to
resume completed units. Failed children have FAILED.json and worker.log. Do not mix changed source
or settings into an existing plan; use a new --out directory.

`profile_summary.{json,md}` shows per-band c/v/o, nested device timings, counts and actual ranges.
DONE means all units finished; inspect per-band status for usable measurements. No model loading or
CUDA compilation/execution runs on login. CPU gate: tests/test_native_phases.py.

Context length follows B3's committed-prefix convention and includes the pending token. It is
not the cached-L convention of a vLLM prefill API timer. The reported v is sparse-specific because
it includes native score work; do not reuse it as a common bare-target v for quant-only drafts.

Prefill uses32 tokens/request per native chunk in both modes, bounding the full-vocabulary
warper temporaries at batch8. Initial prefill is excluded from target/decode cycles. This does
not change the one-token draft or k+1-token verification query geometry of measured phases.

## Batch8 admission correction (v3)

The native oracle admits one request per iteration even with available capacity. With equal-length
inputs this staggered prefill completion and all later speculative phases: v2 had **zero** pure
batch8 verification iterations, while every verification-bearing iteration contained exactly one
request's round. Relaxing sample-count/band filters cannot recover pure batch8 costs from that trace.

The component profiler now repeats native oracle admission before the first forward until the initial
batch is full or native admission makes no progress. Every capacity check and native request setup is
retained. This runtime wrapper applies to full/Pillar and warmup/measurement; upstream and D2 correctness
sources remain unchanged. Equal input lengths/chunks then synchronize prefill completion. Strict full-k,
full-batch, nonterminal, post-cold, same-band eligibility remains unchanged. This is an explicitly
synchronized component experiment, not throughput under the default production admission policy.

Fresh batch8 rerun (do not resume v2 with changed sources):

```bash
code/scripts/hqsub.sh D2_phases_v3 hf 3 -- code/scripts/profile_sparsespec.py --batches 8 --out results/D/phases_v3 --max-seconds 2700
```

The v2 batch1 4k ratio anomaly is driven by a slower baseline, not faster sparse drafts: full target
mean29.51ms and sparse draft24.78ms, versus roughly15.9–16.2ms and19.7–19.9ms at1k/8k/16k. Both model
and host components increased. The stored trace cannot attribute this to clocks, contention or host
load; do not infer a context-dependent kernel crossover without a controlled repeat/telemetry.

## Synchronized cold-start buffer limit near16k

At batch8 and L16384, v3 fails during Pillar warmup's first cold draft. `PillarCachePtr.from_kv_cache`
initially loads the complete prefix as recent indices; the first synchronized cold wave needs more than
8*16384 indices per flattened layer/head buffer. `MAX_TOTAL_DRAFT_KV_LEN=128*1024` with a strict `<`
check is exceeded. This is separate from physical KV pool capacity, steady-state sparse budget, and
VERIFY's256k index bound. Lazy/staggered native admission can run16k without this simultaneous cold wave.
The public run_inference signature has no buffer-size knob; class constants feed JIT code and layouts.
Upstream code and compiled sizes are retained. Preserve the original failed artifact and baseline's
207valid16k target steps; no matching sparse16k c/v/o was measured there.

A nearby two-unit supplement fits without native changes:

```bash
code/scripts/hqsub.sh D2_phases_15k hf 3 -- code/scripts/profile_sparsespec.py --batches 8 --contexts 15360 --out results/D/phases_b8_15k --max-seconds 2700
```

Report actual context bands.15360 is not16384. Its9eligible source prefixes produce a different first8
cohort: aime2024:78 replaces math500:prealgebra/874 versus v3. Full/Pillar within the supplement remain
matched; cross-context R/serializedS comparisons also reflect that cohort change.

## Representativeness and native workload comparison

Both this profiler and D2_native use BF16 TP1 with cuda_graph=False and async_cpu=False. Native custom
FlashInfer/persistent attention, score and selection kernels remain enabled; those are independent of
graph replay and host/GPU overlap switches. The profiler additionally synchronizes disjoint component
scopes and uses bulk initial oracle admission with pure naive phase scheduling. Its c/v/o are measured
costs of that eager serialized experiment, not intrinsic attention-kernel ratios or production bounds.
At1k/4k/8k v3 native draft c remains about1.20–1.28, with serialized nativeS below1; this does not establish
how an optimized graph/overlapped implementation would perform, nor a combined-W4 engine result.

D2_native uses greedy mixed-phase scheduling and lazy oracle admission with only timing-boundary
synchronization, the PyTorch sampler and per-round/request observability. Report its observed output
tokens/engine-second alongside components as a less-instrumented eager workload comparison. Model
load/warmup are excluded, initial prefill and partial-batch tails included. Peakactive8 is not constant
batch8. Full/Pillar outputs and termination differ, strictparityFAIL, and repetitions/clock telemetry
are absent. Neither experiment is optimized-production evidence. Exclude4/6input units from a requested-
batch>=8 cohort; aggregate matched completed8input chunks by total tokens/total time, not mean ratios.
