# D2 native engine checks

Run from `final_project`, after `results/D/sm80/{DONE,kernel_gate.json}` report D1 PASS:

```bash
code/scripts/hqsub.sh D2_native hf 3 -- code/scripts/check_sparsespec.py --out results/D/checks --max-seconds 2700
```

The HF environment runs only the controller. Each GPU worker uses the existing SparseSpec
`.venv/bin/python` directly, preserving D1's custom FlashInfer editable installation. Do not
resync that environment. No upstream file is edited. CPU-only preflight:

```bash
code/envs/hf/.venv/bin/python code/scripts/check_sparsespec.py --dry-run --out results/D/checks
```

The plan contains 14 atomic chunks: 20 fixed MATH development prompts / mode (3 chunks each),
and the same 30 pilot problems as A2 / mode (4 chunks each). Modes are native full-cache
non-speculative and native Pillar speculative. All use Qwen3-1.7B BF16, max batch 8, k=8,
rho=.05, minimum 128, cap 16384. `--suite greedy|sampled` and `--unit sampled_pillar_00`
can restrict work while retaining the full immutable plan. Each chunk reloads the model;
complete `result.json` chunks are reused. Relevant source digests, exact model/source revisions,
inputs, seed, batching and configuration must match to resume. Unrelated Git commits are allowed.

The controller stops at 45 minutes, terminates an unfinished child's process group if needed,
and leaves PAUSED.json. Repeat the same command: completed chunks survive; an interrupted chunk
restarts. Child errors leave FAILED.json and worker.log. DONE means every chunk finished;
**summary.json/greedy_parity.gate** separately records correctness PASS or FAIL. A preflight
with no data emits `status: pending`, never a performance or correctness success.

## Sampling and raw tokens

Pinned SparseSpec's default sampler implements temperature alone. The worker replaces its
Sampler.forward **in memory for both modes** with our tested `warp_probs` (temperature .6,
top-k20, top-p .95), followed by categorical exponential-race sampling. Greedy uses the same
one-hot argmax adapter in both modes. Native attention, scheduling, cache selection and
rejection kernels remain unchanged. Seeds are per chunk, with a reset after warmup; they
are not per request, and sampled native modes need not produce identical trajectories.
The offline HF `main` reference must resolve to the manifest's exact model revision.

Greedy parity compares native returned raw token IDs, including EOS and any cap overshoot.
No tie exemptions are inferred. Every mismatch fails; first differing position/tokens are
reported. An additional EOS-only diagnostic helps distinguish native EOS stripping from
content divergence. The pinned speculative scheduler can remove EOS from returned sequences
and perform extra work around short terminal sequences. We observe this behavior without
fixing it or hiding it. Raw token lists, cap-clipped accounting lists and removed-token counts
are retained. Sampled accuracy/length summaries are separated by benchmark; counts use capped
native returned tokens, with the explicit limitation that stripped EOS markers are absent.

## Timing and acceptance

Each chunk warms the same loaded model/cache/scheduler on the same prompts with 32 output
tokens. Then it synchronizes, resets the seed and GPU peak memory counter, and measures
one real scheduler invocation through a final CUDA synchronization. It excludes model loading,
initial kernel/graph setup and warmup. It includes prefill, decode, Python scheduling,
our sampler and round instrumentation. CUDA graphs are disabled for both modes; this is
an instrumented eager native-engine workload measurement, not a tuned fused-engine bound.
Peak observed active requests is exported alongside configured max batch; check it reaches 8.
Different sampled trajectory lengths make the result workload throughput, not fixed-work
kernel speedup or cross-engine latency. Request wall times are explicitly amortized.

`acceptance.json` exports every sampled native verification round with problem/dataset,
context length, actual proposal count (including staggered first rounds), native accepted
proposal count, native output count, native recent-window count, EOS/cap-clipped accepted
and appended counts, correction/bonus flags and terminal reason. E[R] includes one
correction/bonus, whereas acceptance is accepted proposals / proposals. The recent count is
native output count + 1: accepted proposals + 2. Primary steady comparison with HF sparse-only
uses full-k, nonterminal rounds; all native rounds are also summarized. Native first normal
output tokens precede the exported verification rounds. Round sums therefore do not equal
full sequence lengths. Post-terminal native work is exported with zero semantic appended tokens.
Use per-problem clustering and matched context/selection/cold-start regimes for cross-engine
comparisons; these native aggregate means alone do not establish HF/native agreement.

CPU gate: `OMP_NUM_THREADS=2 code/envs/hf/.venv/bin/python -m pytest code/tests/test_sparsespec_check.py -q`.
Real model correctness and performance require the GPU run; no model inference runs on login.
