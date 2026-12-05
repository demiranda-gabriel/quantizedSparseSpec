# Method and terms

## Self-speculative decoding

A language model generates one token per forward pass. Speculative decoding replaces most of those passes
with cheaper ones:

1. **Draft.** A cheap model generates `k` tokens, one per step. `k` is the *draft length*.
2. **Verify.** The full model scores all `k` drafted positions, plus the position after them, in a single
   forward pass.
3. **Keep.** Draft tokens are accepted from the left until the first rejection. The full model then
   supplies one token itself: a replacement at the rejection, or a bonus token if all were accepted. A
   round therefore yields between 1 and `k + 1` tokens.

In *self*-speculation the cheap model is the full model with something removed. We use three versions.

| Draft | What is removed | Why a step gets cheaper |
|---|---|---|
| 4-bit weights | 12 of the 16 bits of every linear-layer weight (GPTQ, groups of 128; embeddings and the output layer stay 16-bit) | A step reads four times less weight memory. This cost is fixed per step and grows with model size. |
| Sparse attention | 80% of the context: each attention head reads the 20% of past tokens (at least 128) with the highest attention scores in the last verification pass | A step reads less of the cache. This cost grows with batch size × context length. |
| 4-bit + sparse | both | both |

The verifier always uses 16-bit weights, the full cache and full attention. All versions share one cache
and one set of 16-bit weights; the 4-bit weights are an additional packed copy.

## Why the speedup is what it is

A round yields `E[R]` tokens on average, which plain decoding would need `E[R]` steps to produce:

```
S = E[R] × T_base / (k × T_fast + T_verify + T_overhead)
```

`T_base` is the time of one full-model step, `T_fast` of one draft step, `T_verify` of the verification
pass, and `T_overhead` everything outside the model (sampling, the acceptance test, bookkeeping). Poster
panels 1, 2 and 3 measure `T_fast`, `E[R]` and `S`.

Breaking even needs a draft step much cheaper than a full step, because every round also pays for
verification. This explains the three main observations:

- **Sparse attention alone is slower than the full model.** Its step is only about 1.15 to 1.20 times
  cheaper at our batch sizes, which does not cover the verification pass.
- **It still helps on top of 4-bit weights.** Once the weights are cheap, reading the cache is a larger
  share of what is left, so removing most of it matters.
- **It helps more as batch size × answer length grows**, because the cache grows and the weights do not.

The SparseSpec paper reports up to 2.13× over vLLM with sparse attention alone. It runs up to 256 requests
at once with answers of about 10,000 tokens on H100 GPUs, where attention is most of a step. One 40 GB A100
holds about 65,000 cached tokens in total, so attention is a much smaller share of each step for us.

## The sort-free sampler

Sampling with top-k 20 and top-p 0.95 was implemented upstream by sorting all 151,936 vocabulary scores
for every sampled position. After top-k only 20 scores survive, so the sorted row is known without
sorting. `qspec/fast_warp.py` builds it directly and then does the same arithmetic. At batch 16 with answers
up to 4,096 tokens this cut the sampling time from about 12 ms to 4 ms per round, and it is bitwise equal to
the sorted version. Together with the other loop optimizations, the unmodified model became 3 to 4.5% faster
at batch 8 and 16 and drafting 6 to 11% faster, because drafting samples about twice as many positions per
generated token (at batch 32 with short answers: about 10% and 19 to 21%). The measurements are in
`archive/results_summary/p7_20261129/t2_report.md`.

## Terms used in the code and data

| Term | Meaning |
|---|---|
| `bf16_full` | The full model: plain decoding, 16-bit weights, full attention. "base" in the results table. |
| `w4_full` | Draft with 4-bit weights and full attention. `q4` in the results table. |
| `bf16_sparse` | Draft with 16-bit weights and sparse attention. `sparse20` in the results table. |
| `w4_sparse` | Draft with both. `q4_sparse20` in the results table. |
| arm | One of the four settings above, run as a separate worker process. |
| round | `k` draft steps, one verification pass, one bookkeeping step. |
| `DRAFT`, `VERIFY`, `STALL` | The three kinds of engine iteration in a round. `STALL` is the bookkeeping step: accept or reject, cache rollback, new sparse selection. |
| `E_R`, `tokens_per_round` | Mean tokens a request commits per round, at most `k + 1`. |
| cap | Maximum answer length of a run (`--diagnostic-cap`). An answer cut at the cap is graded incorrect. |
| filler | A request that is not graded and keeps the batch full after graded requests finish. |
| budget ratio | Share of its cached context that a sparse draft reads (0.2 in all poster runs). |
| timing-only, instrumented | Runs without, and with, per-token probability recording and GPU timers. |
| Marlin | The GPU kernel that multiplies 16-bit activations by packed 4-bit weights. The copy shipped with vLLM 0.12 is used. |
| gate, proof | A file written by a GPU check that a kernel computes the right result on this hardware. Runs refuse to start without the proofs they need. |
| overlay | A private patched copy of the engine's `serve/` package, written into each run's output directory. |
| Pillar | SparseSpec's name for its sparse attention ("PillarAttn"). |
