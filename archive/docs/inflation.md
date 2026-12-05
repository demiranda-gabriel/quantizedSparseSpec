# A3 capped-protocol analysis

From `final_project/`, after any completed A2 samples exist:

```sh
uv run --project code/envs/hf python code/scripts/analyze_inflation.py --runs results/A/pilot_vllm_bf16 results/A/pilot_vllm_w4 results/A/pilot_hf_bf16 results/A/pilot_hf_w4 results/A/pilot_hf_w3 --allow-missing --out results/A/summary
```

Outputs are `inflation.json` and `inflation.md`, replaced atomically on reruns. Until records
exist, these contain an explicit pending status and missing-input list. They never contain
synthetic measurements. Without `--allow-missing`, absent input files are an error. Each input
is a run directory or records.jsonl file; nested smoke-test outputs are not scanned automatically.
Only newline-complete records are read, so an active producer's partial final write is ignored
without modifying the run. Identical copies are deduplicated; conflicting duplicate samples fail.

Each protocol group fixes model/revision, backend/version, activation/KV dtype, sampling
parameters and token cap. A quantized setting is compared only with BF16 in that same group.
Reports are separate for MATH-500, AIME 2024 and AIME 2025 (the latter includes both exams).
Each setting reports accuracy, retained sample/problem counts, truncation rate, mean/median
generated/thinking/answer lengths, and length summaries by correctness.

The default primary length is total generated tokens, including the producer's special-token
accounting. `--length-field think_tokens` selects thinking length instead; use a separate output
directory when retaining both reports. All truncated/incorrect samples remain in the analysis.
Input counts must obey the producer's cap, think+answer=total, and truncated=>incorrect invariants.
Claims apply to the observed capped protocol min(T,C); no uncapped length is inferred.

For every paired problem, compute the mean selected length over **all available repeats** in
each setting, then divide setting mean by BF16 mean. The primary estimate is the arithmetic
mean of these per-problem ratios. It is distinct from a pooled token-total ratio. The 95%
percentile bootstrap resamples whole problems, keeping their repeats together (5,000 replicates,
seed 20261122 by default). JSON retains paired means, repeat counts and unmatched-problem counts.
Different observed repeat counts are reported explicitly; partial runs give partial coverage.

Zero BF16 length makes the selected ratio undefined, and is reported rather than silently
excluded. One paired problem yields a point estimate but no confidence interval. “Inflation
present” requires the lower CI bound to be strictly greater than 1.05; other cases are labeled
not established/insufficient data. The inference concerns the measured problem cohort and cap.

CPU/canned gate:

```sh
OMP_NUM_THREADS=2 uv run --project code/envs/hf pytest code/tests/test_inflation.py -q
```

Tests include clustered repeats, strict 1.05 boundary, unmatched problems, incompatible
backends/caps/revisions, separate datasets, zero denominators, active JSONL tails, duplicates,
truncation retention and the actual JSON/Markdown CLI. No model/framework imports are required.
