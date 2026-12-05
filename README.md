# Lossless acceleration of long-form reasoning with quantized sparse self-speculative decoding

Final project for MIT 6.5940 (TinyML and Efficient AI), Fall 2026, Group 5:
Gabriel de Miranda, Arul Kolla, Yang Li, Sukrith Velmineti.

**The claim.** A reasoning model can be made up to **1.46× faster on one GPU without changing the
distribution of its outputs**. A cheaper copy of the same model drafts several tokens, and the full model checks all of them in
one pass. The cheaper copy uses 4-bit weights, sparse attention, or both. No second model is trained or
loaded.

**Poster:** [`poster/poster.pdf`](poster/poster.pdf). A two-page reader's guide is in
[`poster/guide.tex`](poster/guide.tex).

![Best draft and speedup for each batch size and answer length](poster/figures/fig_regime_map.png)

*Speedup over the unmodified model (Qwen3-8B, one NVIDIA A100 40 GB), for each batch size and maximum
answer length. Each cell names the best draft and its length. This is panel 4 of the poster.*

## Results

All numbers are tokens per second divided by the tokens per second of the unmodified model, measured in
the same job with the same batch size and answer length. Each is the mean of two runs.

| Workload (Qwen3-8B) | 4-bit weights | Sparse attention | 4-bit + sparse | Best |
|---|---|---|---|---|
| Batch 32, answers ≤ 1,024 tokens | 1.15× | 0.83–0.87× | 1.15× | 1.15× |
| Batch 16, answers ≤ 4,096 tokens | 1.24× | 0.92–0.94× | 1.34× | **1.34×** |
| Batch 8, answers ≤ 8,192 tokens | 1.33× | 0.94–0.96× | 1.46× | **1.46×** |

What the measurements show:

1. **Same output distribution, faster.** Up to 1.46× at batch 4 to 8, 1.34× at batch 16 and 1.15× at
   batch 32. Individual sampled answers differ from run to run, as they do between two seeds of the
   unmodified model; the share of correct answers stays within the sampling noise of one run (poster
   panel 6).
2. **The two techniques are complementary.** 4-bit weights help in every workload. Sparse attention alone
   is slower than the unmodified model, but it adds to 4-bit weights once batch size × answer length
   reaches about 32,000 tokens. That holds in seven of the eight workloads at or above that size; at
   batch 32 with answers up to 1,024 tokens the two are tied (1.153× without and 1.147× with sparse
   attention).
3. **Choose the draft once per workload.** A simple rule on batch size × answer length gains about 3%
   over one fixed draft. Switching the draft while a workload runs gains under 1%, so we did not build it
   into the engine.
4. **Model size matters.** Qwen3-1.7B gains 1.04–1.15×, and only with sparse attention.
5. **Memory limits the gain.** For Qwen3-8B on one 40 GB GPU, the largest workloads that fit had batch
   size × answer length of 65,536 tokens. This is not a sharp line: batch 32 with answers up to 2,048
   tokens has the same product and did not fit, because prompts and reserved slots also take cache space.

## Verify the results

There are three levels, from five minutes on a laptop to the full measurement.

**Level 1: no GPU, about one minute.** Run from the repository root. This recomputes every number printed on the poster from the
committed results table (294 runs), independently of the plotting code, and reports any mismatch.

```sh
python3 experiments/poster/verify.py
```

Expected last line: `88 checks, 0 failed`. To also rebuild the six figures and compare what they plot
with the committed figures (needs [uv](https://docs.astral.sh/uv/)):

```sh
uv run --no-project --with matplotlib --with numpy python experiments/poster/verify.py --figures
```

The CPU test suite covers the sampling rule, grading, memory planning and the engine integration:

```sh
uv sync --project envs/hf
OMP_NUM_THREADS=2 uv run --project envs/hf pytest tests -q
```

**Level 2: one A100, about one hour after setup.** Rerun the two runs behind the headline number: the
unmodified model and the best draft (4-bit + sparse, draft length 7) at batch 8 with answers up to 8,192
tokens. Each took us about 20 minutes, and the draft's run is followed by its validation. Setup takes
longer than the runs, because the engine and the 4-bit weights have to be built first; follow
[`docs/setup.md`](docs/setup.md) and section 1 of [`docs/reproduce.md`](docs/reproduce.md), then:

```sh
bash code/experiments/poster/run_all.sh 8b_b8_c8192_r1_base 8b_b8_c8192_r1_q4_sparse20_k7
uv run --project code/envs/hf python code/experiments/poster/build_table.py
```

`run_all.sh 8b_b8_c8192` runs the whole workload instead (32 runs, about 10 GPU-hours).

Run these two commands from the project directory that contains `code/` (see the setup guide). Then
compare `results/poster_grid/grid.csv` with `experiments/poster/data/grid.csv`. On our GPU the two repeats
of the best draft at this workload gave 1.455× and 1.457×. Across the 15 workloads the two repeats differed
by under 3% in all but one (batch 4, answers up to 2,048 tokens: 1.30× and 1.55×).

**Level 3: the full grid, about 100 GPU-hours.** `bash code/experiments/poster/run_all.sh` with no
argument. See [`docs/reproduce.md`](docs/reproduce.md).

## From the poster to the code

| Poster panel | What it shows | Figure function in [`poster/make_figures.py`](poster/make_figures.py) | Data in `experiments/poster/data/` |
|---|---|---|---|
| 1. How cheap is each draft? | Time of one full-model step over one draft step | `fig_draft_cost` | `grid.csv`, columns `t_base_step_ms`, `t_draft_step_ms` |
| 2. How often is each draft right? | Tokens gained per round against draft length | `fig_accept` | `grid.csv`, column `tokens_per_round` |
| 3. Speedup against draft length | Speedup at three workloads | `fig_speedup_vs_k` | `grid.csv`, column `ratio_all` |
| 4. Which draft wins where? | Best draft per batch size and answer length | `fig_regime_map` | `grid.csv`, column `ratio_all` |
| 5. Is adapting the draft worth it? | Gain from choosing or switching drafts | `fig_adaptive` | `grid.csv` and `switching_gate.json` |
| 6. Is accuracy preserved? | Share of problems solved | `fig_accuracy` | `accuracy.json` |

`grid.csv` has one row per run. [`experiments/poster/build_table.py`](experiments/poster/build_table.py)
builds it from the run directories, and its docstring defines every column.

## How it works

One round has three steps.

1. **Draft.** The cheap model generates `k` tokens, one after another.
2. **Verify.** The full model scores all `k` positions in a single forward pass.
3. **Keep.** Draft token `x` is kept with probability `min(1, p(x)/q(x))`, where `p` and `q` are the
   probabilities the full model and the draft give it. At the first rejection the full model draws a
   replacement from the part of `p` that `q` under-covered. This is the speculative sampling rule of
   Leviathan et al. (2023), and it makes every emitted token distributed exactly as if the full model had
   sampled it.

The three drafts are the full model with **4-bit weights** (GPTQ, run with the Marlin GPU kernel), with
**sparse attention** over 20% of the context and at least 128 tokens (the SparseSpec method), or with
both. The verifier always uses 16-bit weights and full attention, and the drafts share its cache.

Where to read the implementation:

| File | What it implements |
|---|---|
| [`qspec/spec.py`](qspec/spec.py) | The acceptance rule as pure functions over probability tensors. Start here. |
| [`qspec/real_sampling.py`](qspec/real_sampling.py) | The same rule, batched, as the engine runs it. |
| [`qspec/w4_draft.py`](qspec/w4_draft.py) | The 4-bit draft: the model's linear layers routed to packed 4-bit weights during draft steps. |
| [`qspec/full_draft_cache.py`](qspec/full_draft_cache.py) | Full attention during draft steps, for the 4-bit-only draft. |
| [`qspec/fast_warp.py`](qspec/fast_warp.py) | Top-k and top-p sampling without sorting the vocabulary, bitwise equal to the sorted version. |
| [`qspec/real_modes.py`](qspec/real_modes.py) | The engine loop: drafting, verification, request loading, timing. |
| [`scripts/benchmark_real_8b.py`](scripts/benchmark_real_8b.py) | The entry point of every measured run. |
| [`third_party_patches/`](third_party_patches/) | Our changes to the SparseSpec engine, as patch files. |

[`docs/method.md`](docs/method.md) explains the method and the terms used in the code.
[`docs/correctness.md`](docs/correctness.md) states what "lossless" means here, what was checked on every
run, and what was not established.

## Repository layout

| Path | Contents |
|---|---|
| `qspec/` | The library: 36 modules that the measured runs execute. |
| `scripts/` | Entry points: data preparation, quantization, engine build, kernel proofs, the benchmark and its validation. |
| `experiments/poster/` | The grid behind the poster: plan, runners, table builder, committed data, `verify.py`. |
| `poster/` | Poster source, figures and figure script. |
| `tests/` | CPU tests for `qspec/` and `scripts/`. |
| `docs/` | Method, correctness, setup and reproduction guides; `docs/notes/` holds engineering notes written during development. |
| `envs/` | Four pinned Python environments (uv projects with lock files). |
| `third_party_patches/` | Patches to the SparseSpec engine. The engine itself is cloned at a pinned commit, see `docs/setup.md`. |
| `archive/` | Exploration code that the poster results do not use, with a summary of what was concluded. |

## Limitations

- **One GPU, one task family.** All measurements are on one A100 with 30 math problems (20 from
  MATH-500, 10 from AIME 2024 and 2025), sampled with two seeds (60 graded answers per run). The workload
  with answers up to 16,384 tokens uses one seed (30 graded answers) so that a run fits its time budget.
- **Two runs per number.** The values are means of two runs, which gives a range and not a confidence
  interval. The two runs of the unmodified model share a seed and give identical answers, so the noise band
  in panel 6 is a calculated binomial standard error, not a measured spread.
- **Short answer limits cut answers off.** At 1,024 and 2,048 tokens almost no answer finishes, so those
  workloads measure speed only. Accuracy is reported for limits of 4,096 tokens and above.
- **Throughput counts every output token** while the batch is kept full, including the requests that
  refill a finished slot.
- **Exactness is checked against our own engine**, not against an independent implementation. See
  [`docs/correctness.md`](docs/correctness.md).
- **Panel 5, second group** (switching while a workload runs) was measured on 28 November with the
  engine version before the sort-free sampler.
- **The code targets one setup.** It expects the directory layout of `docs/setup.md`, an A100, and
  per-GPU proof files that have to be regenerated on your hardware.

## Credits and licence

The engine is [SparseSpec](https://github.com/sspec-project/SparseSpec) (arXiv:2512.01278), with GPU
kernels from FlashInfer and the Marlin kernel shipped with vLLM. The 4-bit weights are produced with GPTQ
through llm-compressor. See [`THIRD_PARTY.md`](THIRD_PARTY.md).

The code was implemented and reviewed by AI coding agents (Claude and Codex) under the direction of
Gabriel de Miranda. Exact code state of the measured runs: git tag `poster-runs`.

Our code is released under the MIT licence, see [`LICENSE`](LICENSE).

References: [1] Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
[2] SparseSpec, arXiv:2512.01278. [3] Frantar et al., GPTQ, ICLR 2023. [4] Frantar et al., MARLIN,
arXiv:2408.11743. [5] QuantSpec, arXiv:2502.10424. [6] TriForce, arXiv:2404.11912.
