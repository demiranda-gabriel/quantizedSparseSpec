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
