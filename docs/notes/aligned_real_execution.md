# P2.9 real-prompt execution

`benchmark_aligned_real.py` launches isolated GPU workers for BF16 full, BF16 sparse, and W4 sparse,
at B8/16/32 with matched target/packed/reserve charges and identical KV capacity. Default reserve is
4/5/6GiB respectively. It consumes the committed60-observation workload prepared by A0. Sampling is
the project's exact T=.6/top-p.95/top-k20 warp and cap16384, with EOS151643/151645 inclusive.

The driver retains the native async device/host barriers, probability scatter/gather and state
transitions. Every speculative round executes k DRAFT, VERIFY, STALL. Role selection is fresh on
every forward; only DRAFT may use packed weights. It replaces native EOS/cap completion, which drops
EOS and can overshoot, with inclusive clipping before rollback. It filters selected-index updates
for retired requests before GPU pointer dispatch. Full decoding drains outstanding lookahead before
refill; speculative refill happens after completed STALL. Target-only synchronous prefill pauses
survivors, moves finished prefixes out of the prefill batch, and rejoins all slots at DRAFT0.
No partially filled draft GEMM is executed. Native source files and synthetic producers are unchanged.

The measured window includes initial prefill, subsequent refill, all sampling/rejection/support
capture, and boundary drains. Loading/capture/local preflight and subsequent compression/grading
are excluded. Reports include all committed output tok/s, scored goodput, E[R], accepted proposals,
per-output context distribution, iteration context/occupied batches, filler completions/tokens and
censored filler prefixes. Primary shared-grader accuracy always covers the same60 scored observations.
Shorter runs never silently omit long unfinished answers. KV or512k packed-index exhaustion is an
explicit infeasible result with no throughput/accuracy. A time-limited partial arm is diagnostic only.
Completed whole arms resume independently; incomplete arms restart from deterministic observation
seeds. Each invocation is bounded below50min; default inference budget1800s leaves setup headroom.

Before each native rejection, independent snapshots of generated warped q and sampled proposal IDs
are compared bitwise with actual gathered rejection inputs. The W4 arm additionally requires the
selected draft wrapper and exactly4 packed modules per layer, with0 in the target. CPU negative tests
demonstrate q, token or role substitution fails. A real GPU PASS is required before claiming this
sentinel ran. Every committed output, including EOS and filler tails, has a lossless CSR target
probability trace. Large top-k cutoff ties expand support rather than dropping probabilities.

Smoke first (diagnostic cap64, explicitly not the16k poster workload):

```sh
code/scripts/hqsub.sh P2_real_smoke hf 3 -- code/scripts/benchmark_aligned_real.py --batches 8 --diagnostic-cap 64 --arm-seconds 600 --out results/P2/aligned_real_1p7b_smoke_p29 --max-seconds 2700
```

Real run after smoke passes (controller may pause between whole arms; repeat identical command):

```sh
code/scripts/hqsub.sh P2_real_1p7b hf 3 -- code/scripts/benchmark_aligned_real.py --batches 8,16,32 --out results/P2/aligned_real_1p7b --max-seconds 2700
```

Use `--unit b8_w4_sparse` etc for a particular arm. One controller owns an output lock. Its hf parent
executes the native SparseSpec interpreter with the existing custom FlashInfer environment. Sources,
overlays, workload, Marlin and native kernel proofs are fingerprinted. No uv sync or source mutation.
The real overlay uses git apply of the same canonical checked patch because GNU patch's owner
restoration fails with EINVAL on this login-node sandbox's Lustre mount.

Independent target law gate, per measured arm, runs in the hf environment on GPU:

```sh
code/scripts/hqsub.sh P2_real_exactness_b8_w4 hf 3 -- code/scripts/check_aligned_real_exactness.py --run results/P2/aligned_real_1p7b --unit b8_w4_sparse --max-seconds 2700
```

It teacher-forces the pinned original dense BF16 HF model with SDPA and64-token chunks at each actual
emitted prefix. Every row must have full-vocabulary TV<=.02 and maximum probability error<=.01.
Those bounds are declared before GPU output. Argmax differences within.01 probability gap are reported
as near ties but never exempt a row from either bound. Every EOS, completed filler and censored filler
prefix is included. Coverage or trace corruption fails closed. Per-observation checkpoints resume;
only complete coverage can publish PASS. This certifies agreement within declared BF16 probability
bounds, not bitwise model equivalence. Earlier strict greedy native FAIL remains a separate result.

## Selection retirement correction

The first GPU smoke failed in sparse selection. The original retirement filter removed dead pointer
records but native Pillar still sized np.empty launch inputs by the previous VERIFY count. A partial
retirement could leave uninitialized starts/lengths/k/pointers. The real adapter now compacts complete
live VERIFY rows and uses that count for both topk and selected-index update grids. It delegates other
cache methods unchanged. No CUDA source, minimum128 budget, selected counts or tolerance changed.

Before launch it checks k<=effective length, per-request index and score extents, snapshot GPU-buffer
identity, host/GPU index-indptr agreement, physical pages within the pool and equal to the live owner
prefix, and selected pointers against live selected-buffer allocations with the required dtype/shape.
The host KV array already built by native preparation is retained without another copy. Selected
buffers are separate allocations from physical KV memory, so their pointers are checked against the
live tensor owner; the physical page IDs receive a separate pool bound check. Cold/all-retired
selection launches nothing. A bounded trace and initial/retirement progress snapshots locate the actual
first failing round. Guard and diagnostic costs remain inside measured inference time.

The actual upstream dispatcher has a deterministic CPU regression reproducer: eight previous VERIFY
requests and seven filtered records launch eight rows, with a poisoned uninitialized tail. Tests also
exercise short unequal contexts35-249, ks==length, partial/all retirement, and negative host guards.
No-records-at-failure is not evidence of the first VERIFY: complete records are published only when
the whole arm finishes. The first full-arm batch has only cap64 completions, making partial cap
retirement a plausible trigger; the fixed GPU rerun remains required to establish the observed cause.

Selection-only GPU repro (28 layers/eight KV heads, actual native kernels, no model weights):

```sh
code/scripts/hqsub.sh P2_real_selection_repro_r1 hf 3 -- code/scripts/repro_real_selection.py --out results/P2/real_selection_guard_repro_r1
```

It checks exact selected physical pages for all-live, one/several/all retired cases and rejects bad k,
score bounds and selected pointers before launch. The child sets CUDA_LAUNCH_BLOCKING=1. Follow with:

```sh
code/scripts/hqsub.sh P2_real_sparse_fix1 hf 3 -- code/scripts/benchmark_aligned_real.py --batches 8 --diagnostic-cap 64 --arm-seconds 600 --unit b8_bf16_sparse --launch-blocking --out results/P2/aligned_real_1p7b_smoke_p29_fix1 --max-seconds 2700
```

Remove the unit selector to complete all three arms with the same plan. Failed old bundles remain
untouched and cannot be resumed with changed sources. The launch-blocking flag is stored in the plan;
these cap64/blocking numbers are diagnostics. Throughput runs use the default nonblocking mode and a
fresh output directory. On failure the worker saves selection/iteration diagnostics and preserves the
primary exception even if target-byte auditing also fails in a poisoned CUDA context.
