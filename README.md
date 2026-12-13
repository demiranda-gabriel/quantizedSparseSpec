# Lossless acceleration of long-form reasoning with quantized sparse self-speculative decoding

Final project for MIT 6.5940 (TinyML and Efficient AI), Fall 2026, Group 5:
Gabriel de Miranda, Arul Kolla, Yang Li, Sukrith Velmineti.

**The claim.** On one GPU, a reasoning model decodes at up to **1.46× its baseline throughput while every
token is still sampled from the full model's probabilities**, as computed in the verification pass. A
cheaper copy of the same model drafts several tokens, and the full model checks all of them in one pass. The cheaper copy uses 4-bit weights, sparse attention, or both. No second model is trained or
loaded.

**Final report:** [`report/final_report.pdf`](report/final_report.pdf). **Poster:** [`poster/poster.pdf`](poster/poster.pdf). A two-page reader's guide is in
[`poster/guide.tex`](poster/guide.tex).

![Live demo: the unmodified model and the 4-bit + sparse draft answer the same prompt side by side](demo/demo.gif)

*Live demo (Qwen3-8B, one NVIDIA A100 40 GB per side, batch of 8 requests). Left: the unmodified model. Right: the 4-bit + sparse draft with 7 drafted tokens per round, verified by the unmodified model. The yellow line reports the running speedup, about 1.3× in this recording. Full-resolution video: [`demo/demo.mp4`](demo/demo.mp4). The demo code is on the [`demo` branch](https://github.com/demiranda-gabriel/quantizedSparseSpec/tree/demo/demo).*

![Best draft and speedup for each batch size and answer length](poster/figures/fig_regime_map.png)

*Speedup over the unmodified model (Qwen3-8B, one NVIDIA A100 40 GB), for each batch size and maximum
answer length. Each cell names the best draft and its length. This is panel 4 of the poster.*

## Results

All numbers are tokens per second divided by the tokens per second of the unmodified model. The unmodified
model is run as a separate job with the same batch size, answer length and repeat. Each number is the mean
of two repeats.

| Workload (Qwen3-8B) | 4-bit weights | Sparse attention | 4-bit + sparse | Best |
|---|---|---|---|---|
| Batch 32, answers ≤ 1,024 tokens | 1.15× | 0.83–0.87× | 1.15× | 1.15× |
| Batch 16, answers ≤ 4,096 tokens | 1.24× | 0.92–0.94× | 1.34× | **1.34×** |
| Batch 8, answers ≤ 8,192 tokens | 1.33× | 0.94–0.96× | 1.46× | **1.46×** |

What the measurements show:

1. **Same output distribution, faster.** Up to 1.46× at batch 4 to 8, 1.34× at batch 16 and 1.15× at
   batch 32. Each emitted token is drawn from the probabilities that the full model computes in the
   verification pass, so individual sampled answers differ from those of plain decoding, as they do between
   two seeds of the unmodified model. The share of correct answers stays within the calculated sampling
   noise of one run of the unmodified model (poster panel 6).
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

## Recreate or modify the plots

Every figure of the report and of the poster is drawn by a script in this repository from data committed in
this repository. No GPU and no installation are needed beyond [uv](https://docs.astral.sh/uv/) (or any
Python with `matplotlib` and `numpy`). From the repository root:

```sh
uv run --no-project --with matplotlib --with numpy python report/make_figures.py   # report figures
uv run --no-project --with matplotlib --with numpy python poster/make_figures.py   # poster figures
```

| What | Where |
|---|---|
| Data: one row per measured run (294 runs), with throughput, step times and tokens per round | [`experiments/poster/data/grid.csv`](experiments/poster/data/grid.csv); columns are defined in the docstring of [`experiments/poster/build_table.py`](experiments/poster/build_table.py) |
| Data: graded answers per run | [`experiments/poster/data/accuracy.json`](experiments/poster/data/accuracy.json) |
| Data: switching the draft while a workload runs | [`experiments/poster/data/switching_gate.json`](experiments/poster/data/switching_gate.json) |
| Report figures: one function per figure (`fig_cost_accept`, `fig_speedup_vs_k`, `fig_regimes`, `fig_accuracy`) | [`report/make_figures.py`](report/make_figures.py), output in `report/figures/` |
| Poster figures: one function per panel | [`poster/make_figures.py`](poster/make_figures.py), output in `poster/figures/` |
| Report source | [`report/final_report.tex`](report/final_report.tex), with `references.bib` and `neurips_2026.sty`; compile in `report/` with `tectonic final_report.tex` or pdfLaTeX |

To change a plot, edit its function and rerun the script; colours, labels and sizes are set at the top of
each script and inside each function. Each script also writes the numbers it plotted
(`report/figures/report_values.json`, `poster/figures/*_values.json`), so a change in the data handling
shows up as a diff of those files. The tables further down map each figure to its function and data columns.

## Verify the results

There are three levels, from five minutes on a laptop to the full measurement.

**Level 1: no GPU, about one minute.** Run from the repository root. This recomputes the poster's speed and
accuracy numbers from the committed results table (294 runs), independently of the plotting code, and
reports any mismatch: the cost ratios of panel 1, the 15 cells of panel 4, the headline speedups, the bars
of panels 5 and 6, and the Qwen3-1.7B range. It does not check the setup facts (problems, seeds, hardware)
or numbers quoted from other papers, and it reads the speedups from the table: a pass shows that the poster
agrees with the table, not that the table is right. Levels 2 and 3 address the table.

```sh
python3 experiments/poster/verify.py
```

Expected last line: `88 checks, 0 failed`. To also rebuild the six figures and compare the values they plot
with the committed ones (95 checks; needs [uv](https://docs.astral.sh/uv/)). This covers the individual
points of panels 2 and 3, as a regression check of the plotting code:

```sh
uv run --no-project --with matplotlib --with numpy python experiments/poster/verify.py --figures
```

The CPU test suite covers the sampling rule, grading, memory planning and the engine integration:

```sh
uv sync --project envs/hf
OMP_NUM_THREADS=2 uv run --project envs/hf pytest tests -q
```

Expected: `368 passed` (about 9 minutes on 3 cores) once the pinned engine sources are cloned into
`third_party/` (see `docs/setup.md`). Without them 353 pass and 15 fail with `FileNotFoundError`, because
those tests read the engine's source files.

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

Run these two commands from the project directory that contains `code/` (see the setup guide). The first
ends with `[grid] 2 jobs, 0 failed`. `results/poster_grid/grid.csv` then has two measured rows; compare
column `ratio_all` of the draft's row with the same row of `experiments/poster/data/grid.csv` (1.4545). On our GPU the two repeats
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

## Final report

The final report (NeurIPS format) is [`report/final_report.pdf`](report/final_report.pdf); its LaTeX source is beside it. Its figures and
every number quoted in its text are rebuilt from the same committed results table as the poster, by one
script with no GPU:

```sh
uv run --no-project --with matplotlib --with numpy python report/make_figures.py
```

It writes `report/figures/fig_*.pdf` and `report/figures/report_values.json`. The script does its own
aggregation and does not import the poster's figure code.

| Report figure or table | What it shows | Function in [`report/make_figures.py`](report/make_figures.py) | Data in `experiments/poster/data/` |
|---|---|---|---|
| Figure 2 | Speedup of one draft step; tokens committed per round | `fig_cost_accept` | `grid.csv`: `t_base_step_ms`, `t_draft_step_ms`, `tokens_per_round` |
| Figure 3 | Speedup against draft length at three workloads | `fig_speedup_vs_k` | `grid.csv`: `ratio_all` |
| Figure 4 | Best draft per workload; gain from adding sparse attention against batch size × answer cap | `fig_regimes` | `grid.csv`: `ratio_all` |
| Figure 5 | Outcome of the answers at each answer cap, at the largest batch measured for that cap; accuracy with a draft minus the full model's | `fig_accuracy` | `accuracy.json` |
| Table 1 and the numbers in the text | Round time decomposition, draft selection, Qwen3-1.7B, baseline step times | `numbers` | `grid.csv`, `switching_gate.json` |

Figure 5 replaces panel 6 of the poster. It shows why accuracy is low in the large-batch workloads: on a
40 GB GPU a large batch only fits with a short answer cap, and at short caps most answers are cut off
before they finish.

## How it works

One round has three steps.

1. **Draft.** The cheap model generates `k` tokens, one after another.
2. **Verify.** The full model scores all `k` positions in a single forward pass.
3. **Keep.** Draft token `x` is kept with probability `min(1, p(x)/q(x))`, where `p` and `q` are the
   probabilities the full model and the draft give it. At the first rejection the full model draws a
   replacement from the part of `p` that `q` under-covered. This is the speculative sampling rule of
   Leviathan et al. (2023), and it makes every emitted token distributed exactly as if the full model had
   sampled it from the probabilities of the verification pass.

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
| `qspec/` | The library: 40 modules that the measured runs and their validation execute. |
| `scripts/` | Entry points: data preparation, quantization, engine build, kernel proofs, the benchmark and its validation. |
| `experiments/poster/` | The grid behind the poster: plan, runners, table builder, committed data, `verify.py`. |
| `poster/` | Poster source, figures and figure script. |
| `report/` | Final report: PDF, LaTeX source, figure script, figures and the numbers quoted in the text. |
| `demo/` | Live demo: the full model and the accelerated one answer the same prompt side by side in a terminal. See [`demo/README.md`](demo/README.md). |
| `tests/` | CPU tests for `qspec/` and `scripts/`. |
| `docs/` | Method, correctness, setup and reproduction guides; `docs/notes/` holds engineering notes written during development. |
| `envs/` | Four pinned Python environments (uv projects with lock files). |
| `third_party_patches/` | Patches to the SparseSpec engine. The engine itself is cloned at a pinned commit, see `docs/setup.md`. |
| `archive/` | Exploration code that the poster results do not use, with a summary of what was concluded. |

## Limitations

- **One GPU, one task family.** All measurements are on one A100 with 30 math problems (20 from
  MATH-500, 10 from AIME 2024 and 2025), sampled with two seeds (60 graded answers per run). The workload
  with answers up to 16,384 tokens uses, for Qwen3-8B, one seed (30 graded answers) so that a run fits its
  time budget.
- **Two repeats per speedup.** The speedups are means of two repeats, which gives a range and not a confidence
  interval. For the best draft the two repeats differ by under 3% in 14 of the 15 workloads; at batch 4 with
  answers up to 2,048 tokens they differ by 19%, so that cell's winner is uncertain. The two runs of the unmodified model share a seed and give identical answers, so the noise band
  in panel 6 is a calculated binomial standard error, not a measured spread.
- **Short answer limits cut answers off.** At 1,024 and 2,048 tokens almost no answer finishes, so those
  workloads measure speed only. Accuracy is reported for limits of 4,096 tokens and above.
- **Throughput counts every output token** while the batch is kept full, including the ungraded requests
  that refill a finished slot.
- **The memory limit is an observation, not a hardware constant.** 65,536 tokens is the largest batch size ×
  answer length we measured for Qwen3-8B; prompt lengths and reserved slots change what fits.
- **Exactness is checked against our own engine**, not against an independent implementation. See
  [`docs/correctness.md`](docs/correctness.md).
- **Panel 5, second group** (switching while a workload runs) comes from four traces of a prototype,
  measured on 28 November with the engine version before the sort-free sampler.
- **The reproduction guide was not replayed from an empty machine.** See the last section of
  [`docs/setup.md`](docs/setup.md).
- **The code targets one setup.** It expects the directory layout of `docs/setup.md`, an A100, and
  per-GPU proof files that have to be regenerated on your hardware.

## Reading the poster precisely

The poster is frozen as submitted. Five of its phrases are shorter than the evidence allows; this is how to
read them.

| On the poster | Precise statement |
|---|---|
| "Same answers, faster" (takeaway 1) and "the output is unchanged" (panel "Idea") | Same sampling distribution, not the same tokens. A drafted run gives a different sample from plain decoding, as a second seed would. |
| "the output is exactly the full model's" (panel 2) | Each token is distributed as the probabilities the full model computes in the verification pass. On the states we audited these equal plain decoding in a call of the same shape; calls of different shape agree to rounding error. See [`docs/correctness.md`](docs/correctness.md). |
| "accuracy within run-to-run spread" (takeaway 1) | Every draft's mean accuracy is within one calculated binomial standard error of the full model's. The spread was not measured: the full model's two repeats share a seed and score identically. |
| "two seeds each" (setup) | True except for the Qwen3-8B workload with answers up to 16,384 tokens, which uses one seed (30 graded answers). |
| "relative to the full model in the same run" (setup) | Relative to the full model in a separate job with the same batch size, answer length and repeat. |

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
