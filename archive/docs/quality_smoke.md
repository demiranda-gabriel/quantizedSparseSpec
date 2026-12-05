# Quality smoke analysis

Run from final_project:

```bash
code/envs/hf/.venv/bin/python code/scripts/analyze_quality_smoke.py --allow-missing
```

Default inputs are the six `results/B/quality_smoke_{target,sparse,quant_gptq-w4g128,
combined_gptq-w4g128,quant_gptq-w3g128,combined_gptq-w3g128}` run directories. Override with
`--runs DIR ...`. Outputs: `results/B/quality_smoke_summary/{summary.json,summary.md}`.
No model or GPU is imported. Missing runs are errors unless `--allow-missing` is specified.

Each arm's accuracy, mean/median capped total length, truncation and thinking-end rates use all
available observations, including incorrect and capped samples. These descriptive rates are
sample weighted. Target comparisons use only matching problem/sample indices, average repeats
within each problem, and weight problems equally. Reported effects: accuracy, length, truncation
and thinking-end differences, plus mean per-problem length ratio and a secondary ratio of raw
paired token totals. Percentile95% intervals resample whole problems, keeping repeated samples
together. One problem yields a point with unavailable CI; no target yields an explicit missing
compatible-target status. Missing samples are listed instead of silently changing coverage.

Model/revision, backend/runtime, EOS, sampling, seed, cap, source-config identity and benchmark
separate compatible protocols. Different sparse k/budget or quant export fingerprints remain
separate settings. Conflicting duplicate observations, malformed token/stop/round accounting,
nonterminal EOS, incompatible arm identity, and DONE with missing planned samples are rejected.
Producer records with EOS/revision/source hashes are cross-checked when present. Identical
copied observations are deduplicated. Atomic `samples/*.json` files are read; temp files ignored.

This is a **smoke: detects glaring regressions only**. CIs covering0/1 are not equivalence tests;
a small smoke cannot prove exact sampling or establish population accuracy. No binary quality
PASS is invented by the analysis. Preserve model/cap/benchmark and small-problem coverage in any
write-up. The generation script and B1/B2 invariants provide separate implementation evidence.
