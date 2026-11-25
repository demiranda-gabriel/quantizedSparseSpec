# Qwen3-8B speculative-loop overhead on A100

## Headline

Staging the sampler and using the exact parallel CDF improved absolute throughput in both arms. With the faster FULL arm as denominator, W4 speculative throughput increased from 1.230–1.232× to 1.269–1.271× at batch 8 and from 1.179–1.191× to 1.206–1.209× at batch 16. Each pair used the same 30 questions × two seeds, k=4, cap4096 and timing-only mode. These are two observed runs per configuration.

| Batch | Loop | Repeat | FULL tok/s | W4 tok/s | W4/FULL | Scored-rate ratio | Cohort-wall ratio | E[R] |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Before | 1 | 447.28 | 550.93 | 1.2317 | 1.2222 | 1.2154 | 4.370 |
| 8 | Before | 2 | 449.93 | 553.56 | 1.2303 | 1.2088 | 1.1822 | 4.373 |
| 8 | After | 1 | 495.47 | 629.91 | 1.2713 | 1.2479 | 1.2332 | 4.371 |
| 8 | After | 2 | 494.45 | 627.50 | 1.2691 | 1.2693 | 1.2237 | 4.366 |
| 16 | Before | 1 | 778.37 | 927.16 | 1.1912 | 1.1988 | 1.1882 | 4.361 |
| 16 | Before | 2 | 780.95 | 920.97 | 1.1793 | 1.1674 | 1.1655 | 4.356 |
| 16 | After | 1 | 860.87 | 1040.53 | 1.2087 | 1.2479 | 1.2637 | 4.378 |
| 16 | After | 2 | 861.03 | 1038.48 | 1.2061 | 1.1960 | 1.2152 | 4.361 |

The cohort-wall ratio compares time to finish the same 60 scored observations. Sampled lengths and filler traffic can differ. Each matched pair retained the same target weights, KV pool and charged resources. `trials.json` contains the precise rates, per-phase means and comparisons to the original same-seed outputs. Regenerate it with `python3 code_astra/scripts/summarize_astra_trials.py` from `final_project`.

At B8 the complete steady round fell from 62.49–62.73 to 54.74–54.94 ms; at B16 it fell from 73.14–73.55 to 65.07–65.10 ms. The optimized FULL record files are byte-identical to the original timing records at both batch sizes, including fillers, and every phase/batch/context tuple matches. W4 had 0/60 identical complete scored trajectories in each comparison, including both original-vs-original controls.

## Baseline profile

The timing-only component profiles used the real 60-answer workload, batch 8, k=4 and cap 4096. Means below are milliseconds per logical iteration. Component intervals are inclusive. GPU events span stream execution and any enqueue gaps. Subtracting the model interval from phase wall gives a descriptive estimate; CPU and GPU component times cannot be added together.

| Phase | Unprofiled wall | Profiled wall | Model stream | Wall less model | Warp stream | Categorical stream | Prepare / register host |
|---|---:|---:|---:|---:|---:|---:|---:|
| FULL | 17.733 | 17.802 | 14.930 | 2.872 | 0.897 | 0.522 | 0.206 / 0.547 |
| DRAFT | 9.644 | 9.884 | 6.663 | 3.221 | 0.901 | 0.536 | 0.585 / 0.593 |
| VERIFY | 21.348 | 21.606 | 17.268 | 4.338 | 2.090 | 0.535 | 0.308 / 0.671 |
| STALL | 2.809 | 3.217 | — | — | — | 0.529 within rejection | 0.026 / — |

STALL spent 3.142 ms host wall in request updates. Rejection math spanned 1.323 ms on the GPU, including the residual categorical draw. Gathering draft probabilities and copying target probabilities spanned 0.176 and 0.170 ms. Selection took 0.543 ms inclusive host wall. Simply skipping the empty forward preparation targets 0.026 ms per round.

A short cap128 profile isolated a synchronous host-to-device sampling-index upload after the model and warp. The host waited there for 13.822 ms in FULL, 6.925 in DRAFT and 15.965 in VERIFY. Much of this is required GPU work. Moving the upload lets the host prepare the next iteration during that interval. Profiles and per-component means/medians are in `profile_full`, `profile_w4`, and `profile_wait`. `sampling_components/components.json` separates the standalone warp kernels at all four decode/verify shapes.

## Fold-only comparison

Three short cap128 W4 profiles ran sequentially on one A100. The original round averaged 61.508 ms, fold-only 61.795 ms, and the combined changes 52.579 ms. The fold removed the 0.023 ms empty preparation and showed no isolated speedup in this comparison. Original and fold-only request updates took 3.241 and 3.299 ms. In the combined run, the folded completion averaged 18.410 ms, including 15.072 ms waiting for the outstanding forward and 3.270 ms updating requests. The host now reaches that wait earlier. This explains how the complete round can get faster while its final recorded phase gets longer. Short profiled timings are diagnostic; the headline rates come from the cap4096 timing-only trials. See `fold_ablation/phase_summary.json`.

## Changes and exactness

1. Stage the same per-request RNG draws before forward on the control stream. Regular layouts use a slice selecting the exact original row sequence, including every fifth row for VERIFY. Irregular prefill layouts stage the explicit indices. The forward stream waits on the control stream as before, and staged and cross-stream tensors record their consumer stream to protect storage lifetime. Both base and speculative arms use this path.
2. For 2–16 post-nucleus FP32 rows of width 151936 at top-p 0.95, compute one FP64 scan and subtract preceding row totals to recover the token-ID-order CDFs. The first kept sorted probability crosses 0.05 in at most 151936 entries. Even with conservative FP32 summation error, each positive renormalized probability exceeds 2^-24. Such FP32 values are multiples of 2^-47, so all partial sums across 16 normalized rows fit in the FP64 significand. Row subtraction happens before multiplying by the uniform, preserving the original boundary comparison. All other shapes, and every rejection residual, use the original row scan. The full-vocabulary warp, ties, FP32 normalization, uniform checks, nextafter clamp and right-sided lookup are unchanged.
3. Complete the aligned async STALL immediately inside VERIFY. The original all-STALL preparation builds discarded metadata and returns two nulls without changing request state. The folded path still checks capacity, synchronizes the forward stream, consumes the same verification result, commits/rolls back, compacts and selects live rows, retires requests, records the barrier and flips the buffer phase. It preserves both logical iteration records and both flips. After staging, the folded completion can spend much of its wall time waiting for the outstanding VERIFY forward. Compare complete rounds when interpreting the new phase times.

The fixed-input A100 test matched 87,515,136 full FP64 CDF entries bit for bit and all 2,880 draws, including zero, the largest uniform below one, exact CDF boundaries and ties with thousands of candidates. The categorical operation fell from 0.533 to 0.263 ms at B8 and 0.478 to 0.268 ms at B16. Existing instrumented B8 traces cover 229,839 FULL and 234,272 W4 emitted rows, whose smallest recorded positive probabilities were 0.009925 and 0.008868. The general bound above is independent of those observations.

Fixed-seed CPU tests cover original-vs-candidate proposal probabilities, proposal IDs, corrections, bonuses and RNG streams. The fold test executes the upstream empty preparation on the reference branch, then compares the exact committed tokens, correction/bonus classification, barriers, flips and retirement sequence. The live oracle test also injects a wrong draw and checks that the comparison fails. Production changes are in the Astra worktree at `67a63cf`; the independent live sampler oracle is at `1cd2f47`.

Two live W4 cap64 audits ran an independent original sampler on exactly the same model logits. Each observation had independent reference RNG streams initialized from its original seed. The oracle checked warped probabilities and sampled IDs, actual rejection inputs against independent draft snapshots, accepted/correction/bonus IDs, first-reject positions and RNG state after every round. Both batches passed all comparisons.

| Batch | Logit rows | FP32 entries | Request-rounds | Accepted proposals | Corrections | Bonuses |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15,163 | 2,303,805,568 | 872 | 3,302 | 84 | 788 |
| 16 | 15,585 | 2,367,922,560 | 864 | 3,304 | 67 | 797 |

Both B8 FULL timing repeats pass the unchanged strict replay against the instrumented baseline, including filler tails and phase/context schedules. Both B8 W4 repeats fail it on total emitted tokens. Independent sparse A/A runs of the original engine also yielded 0/60 identical scored completions at each batch size. The held-input result establishes sampler parity on the tested live branches; the independent sparse replay and dense-reference gates retain their earlier failures.

## Reproduction

From `final_project`, this command runs one matched pair in a fresh results directory:

```bash
code/scripts/hqsub.sh astra_reproduce_b8 hf 3 -- code_astra/scripts/run_isolated_jit.py -- code_astra/scripts/benchmark_real_8b.py --batches 8 --arms bf16_full w4_sparse --diagnostic-cap 4096 --arm-seconds 1000 --stage-rows --fold-stall --parallel-cdf --timing-only --out results/P3_astra/reproduce_b8
```

The B16 trial uses `--batches 16`. The second repeat reverses arm order and uses a fresh output directory. Each job runs both arms on its allocated GPU, with separate worker processes and equal charged resources. Model load, graph capture and grading are outside engine wall time. Prefill, refills, EOS/cap handling, sampling and completion are inside. All-slot rates include filler tokens; scored rates exclude filler tokens from the numerator. The older before runs used the same workload and A100 model; before and after were not interleaved on a verified common physical GPU.
