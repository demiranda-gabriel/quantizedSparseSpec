# qspec: exact self-speculative decoding with sparse attention and 4-bit drafts

This repository measures **exact (distribution-preserving) self-speculative decoding** on a single
NVIDIA A100-40GB inside the SparseSpec engine, a research serving engine that reuses GPU kernels from vLLM. The base
model is Qwen3 (1.7B and 8B) with 16-bit (BF16) weights and full attention. The draft ("fast") model
is the same network made cheaper in one of three ways: sparse attention (each request attends to a
small share of its cached context, as in SparseSpec), 4-bit GPTQ weights run with the Marlin kernel,
or both. On Qwen3-8B with real math prompts, **4-bit weights combined with sparse attention that keeps
20% of the context give 1.30× (batch 8) and 1.24× (batch 16)** output throughput over the base model
for answers up to 4,096 tokens, **and 1.34–1.36× for answers up to 8,192 tokens**. The 4-bit draft
alone gives 1.29×, 1.17× and 1.26×. Sparse attention alone is slower than the base model on Qwen3-8B,
and Qwen3-1.7B is at break-even.
The code was implemented and independently reviewed by AI coding agents (Claude and Codex) under
Gabriel de Miranda's direction.

**Start with `report/collaborator_report.pdf`** (11 pages, version 2 of 26 November 2026): it explains the method, what was measured
at each step and what the results do and do not show. This README maps those results to the code.

## Headline results

Qwen3-8B, 30 math problems (20 MATH-500, 10 AIME 2024/2025) × 2 seeds = 60 scored answers,
temperature 0.6, top-p 0.95, top-k 20, k = 4 draft steps per round, optimized engine. Numbers are
output tokens per second relative to the base model measured in the same run.

| Answers up to | Batch | Runs | Sparse alone, 5% (`bf16_sparse`) | 4-bit alone (`w4_full`) | 4-bit + sparse, 5% (`w4_sparse`) | 4-bit + sparse, 20% (`w4_sparse --budget-ratio 0.20`) |
|---|---|---|---|---|---|---|
| 4,096 tokens | 8  | 2 | 0.86× | 1.29× | 1.27–1.28× | **1.30×** |
| 4,096 tokens | 16 | 2 | 0.88× | 1.17× | 1.20–1.21× | **1.24×** |
| 8,192 tokens | 8  | 2 | 0.92× | 1.26× | 1.33× | **1.34–1.36×** |

"5%" and "20%" are the share of its cached context each request attends to in the sparse draft (5% is
the SparseSpec default). Counting only the tokens of the 60 scored requests (filler excluded) gives
1.30–1.31×, 1.25–1.26× and 1.32–1.34× for the 20% combination and 1.27×, 1.19×, 1.23× for 4-bit
alone. The 20% combination was ahead of 4-bit alone in both runs of every setting: by 1% over all
slots (3% scored-only) at batch 8 with 4,096-token answers and by 6–8% in the other two settings.

Qwen3-1.7B (k = 8, answers up to 16,384 tokens, sparse at 5%, optimized loop, two runs per batch
size) is at break-even: 4-bit + sparse gives 1.01–1.02× at batch 8 and 1.11–1.16× at batch 16 over
all slots, but 0.91× and 0.92–1.08× scored-only; sparse alone 0.92–0.93× and 1.07×; 4-bit alone
0.80–0.84×. The Qwen3-1.7B runner is `scripts/benchmark_real_8b.py --model Qwen/Qwen3-1.7B`, the step-grid
runner is `scripts/benchmark_aligned_w4_v4.py`, and `scripts/report_p4.py` / `scripts/report_p4_audit.py`
build the summaries in `results_summary/p4_20261126/`. A sampled audit on the optimized loop (32
verification steps per configuration, including the 20% combination) found verification probabilities
bitwise equal to an ordinary decoding call of the same shape on the same cached state, and different
from one-position calls in 11–12% of rows, as in the earlier audits; the two independent reference
tests remain failed (see the correctness section of the collaborator report).
Batch 16 with 8,192-token answers does not fit the 40 GB card's
reserved KV-cache pool.

**Read these numbers with their caveats.**

- *All-slot throughput.* The headline counts every output token while the batch is kept full; once
  a scored request finishes, an unscored **filler** request takes its slot. Sampled answers differ
  between drafts, so answer lengths and filler volume vary from arm to arm.
- *Few runs.* Two runs per setting at 4,096 tokens give a range, not a confidence interval. The
  8,192-token row and the context-share sweep below are single runs.
- *Correctness evidence is limited.* Headline runs are "timing-only": they skip the per-token
  probability checks. Two planned reference tests of the output distribution **failed for every
  arm, including the base model** (see [Method](#method-in-brief)); the evidence supports a narrower
  claim than "proven identical to token-by-token decoding". Answer accuracy was graded but the sample
  is too small to show quality equivalence (at 8,192 tokens 37, 37, 35 and 34 of 60 correct for base,
  sparse alone, 4-bit alone and 4-bit + sparse, with 23–26 answers cut off at the cap).

Per-step cost explains the ranking. Time of one engine iteration (ms), and the base step divided
by it (Qwen3-8B, real prompts):

| Answers up to, batch | Base | Sparse alone | 4-bit alone | 4-bit + sparse |
|---|---|---|---|---|
| 4,096, batch 8  | 16.0 | 11.7 (1.36×) | 7.5 (2.13×) | 6.5 (2.46×) |
| 4,096, batch 16 | 18.2 | 12.4 (1.47×) | 9.3 (1.96×) | 7.3 (2.50×) |
| 8,192, batch 8  | 17.3 | 11.8 (1.47×) | 8.5 (2.05×) | 6.6 (2.64×) |

Tokens committed per round, E[R] (maximum 5 at k = 4): 4.71–4.73 for 4-bit alone, 4.45–4.48 for
sparse alone, 4.36–4.40 for 4-bit + sparse. Keeping 20 % of the context instead of 5 % raised the
combined draft by +3.3 % / +2.0 % (single runs, pre-optimization engine): a candidate, not a result.

## Glossary

| Term | Meaning |
|---|---|
| `bf16_full` | The base model: normal decoding, BF16 weights, full attention. No speculation. Also called `NORMAL` in records. |
| `bf16_sparse` | Draft = base weights with SparseSpec sparse attention ("PillarAttn"); SparseSpec's own method. |
| `w4_sparse` | Draft = 4-bit GPTQ weights (Marlin kernel) + sparse attention. The combined draft. |
| `w4_full` | Draft = 4-bit GPTQ weights with full attention. The 4-bit-only draft. |
| arm | One of the four configurations above, run as a separate worker process. |
| round | k draft steps, one verification pass by the base model over k+1 tokens, one bookkeeping step. |
| `DRAFT`, `VERIFY`, `STALL` | The three scheduler iteration kinds in a round; `STALL` is the bookkeeping step (accept/reject, KV rollback, new sparse selection). |
| E[R] | Mean tokens a request commits per round (accepted proposals plus one correction or bonus token), at most k+1. |
| cap | Maximum answer length for a run (`--diagnostic-cap`); a capped answer is graded incorrect. |
| filler | Unscored request that keeps the batch full after scored requests finish. |
| context share / budget ratio | Fraction of its cached context a sparse draft attends to (default 0.05, at least 128 tokens). |
| timing-only / instrumented | Runs without / with per-token probability recording and draft-probability checks. |
| GPTQ w4g128 | 4-bit symmetric GPTQ weight quantization with groups of 128; embeddings and `lm_head` stay BF16. |
| Marlin | Mixed-precision 4-bit × BF16 GEMM kernel; the copy shipped with vLLM 0.12 is used, not a vendored one. |
| overlay | A private patched copy of SparseSpec's `serve/` package written into a run's output directory. |

## Method in brief

**Exact speculative sampling.** The draft proposes k tokens from its distribution q. The base model
scores all k in one pass and accepts each proposal x with probability min(1, p(x)/q(x)). At the first
rejection it samples a replacement from the normalized residual max(p − q, 0); if nothing is rejected
it samples one bonus token from p. For a fixed p the emitted token has exactly the distribution p, so
only speed depends on the draft. The pure-function implementation is `qspec/spec.py`; the batched
engine version is `qspec/real_sampling.py`.

**Self-speculation.** The draft is the base model itself, made cheaper:

1. *Sparse attention* (SparseSpec): during `DRAFT` each request attends to 5 % of its past tokens
   (at least 128), chosen from the attention scores of the last verification pass. Saves reading
   the KV cache, whose cost grows with batch size × context length.
2. *4-bit weights*: during `DRAFT` every linear layer uses packed GPTQ 4-bit weights through Marlin.
   Saves reading weights, a fixed cost per step that grows with model size.
3. *Both.*

The verifier always uses BF16 weights, the full cache and full attention. Qwen3-8B uses k = 4
because at k = 8 an upstream score kernel picks a 32-row tile for a 36-row layout and silently skips
rows; the planner rejects k = 8 for 8B. Qwen3-1.7B uses k = 8.

**Speedup formula.** A round yields E[R] tokens that the base model alone would need E[R] steps for:

```
S = E[R] × T_base / (k × T_draft + T_verify + T_book)
```

Break-even therefore needs a draft step much cheaper than a base step, because every round also pays
for verification and bookkeeping (1.8–2.3 base steps per round on Qwen3-8B). The formula describes a
steady round; measured throughput also includes prefill and refills.

**What "exact" means here, and what was verified.** In exact arithmetic the algorithm preserves the
base model's distribution. In BF16 on a GPU, the base model's own probabilities depend on the shape of
the call that computed them (batch composition, chunking, CUDA graph vs eager). What was shown:

- On frozen live engine states, verification returns probabilities **bit-identical** to normal decoding
  of the same tokens on the same cache in a call of the same shape (84,608 of 84,608 rows; both models).
- The rejection step uses exactly the draft probabilities that were sampled from (checked every round
  in instrumented runs).
- No cross-request contamination or dependence on future tokens was found in the tested cases.
- The loop optimizations reproduce the original sampler exactly on identical inputs (fixed-input oracle),
  and `w4_full` produced identical answers and round ledgers before and after optimization for all 60
  scored requests at both batch sizes.

What was **not** established: that a speculative run samples the same distribution as token-by-token
decoding or as Hugging Face Transformers. Scoring one token per call instead of k+1 changes sampling
probabilities in about 12 % of rows (mean total variation ≈ 0.006, max 0.205), and the base model at
one batch size differs from itself at another in the same way. Both pre-registered reference tests
(Hugging Face teacher forcing, and a canonical same-engine replay) failed at similar rates for all three
arms tested on Qwen3-1.7B, including the base model. The new `w4_full` arm has only the fixed-input
sampler and replay checks. Drafting arms with sparse attention are not reproducible token-for-token
between runs (upstream top-k collects winners with an atomic counter); `bf16_full` and `w4_full` are.

## Repository map

| Path | Contents |
|---|---|
| `qspec/` | The Python library: data and grading, exact sampling, draft emulation, 4-bit draft, SparseSpec integration, real-prompt engine driver, correctness diagnostics, loop optimizations. |
| `scripts/` | Command-line entry points. Most are a CPU-safe *controller* (plans, resumes, reports) that launches a GPU-only *worker* in the SparseSpec environment. |
| `tests/` | CPU unit tests (pytest); 46 files. |
| `docs/` | 23 design notes written while the work was done (see [Guide to docs](#guide-to-docs)). |
| `envs/` | Four `uv` projects with lockfiles: `hf`, `vllm`, `quant`, `sparsespec`. |
| `third_party_patches/` | Patch files describing every change to upstream SparseSpec (applied to copies, never in place). |
| `pyproject.toml` | Installs `qspec` (Python 3.12, no runtime dependencies of its own). |
| `third_party/` | *Not tracked.* SparseSpec and its FlashInfer fork, cloned at pinned commits (see Setup). |
| `report/` | `collaborator_report.pdf` (start here), `results_report_v3.pdf` (short internal results report with decision table; `results_report_v2.pdf` is the previous version), `phase2_long_report.pdf` (long internal report; the correctness investigation is its Section 7), their LaTeX sources, figures and figure scripts. |
| `results_summary/` | Small JSON/Markdown summaries of every run quoted in the reports (see `results_summary/README.md`). Raw run directories (ledgers, traces; hundreds of GB) are not in the repository. |
| `DATA_MANAGEMENT.md` | What is tracked in git and what is kept outside it. |

Files marked ★ are the ones to read first.

### `qspec/`

| Topic | File | What it implements |
|---|---|---|
| Data & grading | `data.py` | Pinned MATH-500 / AIME 2024 / AIME 2025 inputs, revision manifest, Qwen3 thinking prompts. |
| | `grade.py` | Final-answer extraction and conservative Math-Verify equivalence. |
| | ★ `generation.py` | `PROJECT` directory resolution, problem selection, resumable streaming output (A1 generation). |
| | `generation_backends.py`, `schemas.py`, `runio.py` | vLLM/HF runners, shared JSONL record formats, frozen run configs. |
| | `inflation.py`, `quality_smoke.py` | Capped-length and accuracy summaries with problem-cluster bootstrap. |
| | ★ `real_workload.py`, `real_workload_8b.py` | The fixed 60-observation real-prompt cohort, refill/filler accounting; retokenization for Qwen3-8B. |
| HF emulation of drafts | ★ `spec.py` | Exact speculative sampling as pure functions over probability tensors. |
| | `drafts.py`, `sparse_attn.py` | Draft constructions and the online speculative loop in Transformers; PillarAttn-style sparse attention emulated in PyTorch. |
| | `offline.py`, `costmodel.py` | Offline overlap along target traces; analytic per-step cost scenarios. |
| 4-bit / Marlin draft | ★ `w4_draft.py` | The 4-bit draft view; emitted verbatim into SparseSpec as `serve/model/w4_draft.py`. |
| | `w4_overlay.py`, `w4_runplan.py`, `w4_manifest_versions.py` | Builds the implementation patch and overlay; validates Marlin proofs and plans memory; accepts legacy and v4 proof manifests. |
| | `marlin_gate.py`, `marlin_reference_v4.py`, `checkpoint_shards.py` | Marlin layout checks, the FP32-reference proof schema used for 8B, sharded checkpoint inventory. |
| | `w4_preflight.py` | Allocated-GPU integration smoke test (not a full exactness claim). |
| | ★ `full_draft_cache.py` | The `w4_full` arm: makes `DRAFT` rows use full attention inside the Pillar cache family. |
| SparseSpec integration | `sparsespec_build.py`, `sparsespec_check.py` | Source pins, build environment, compute-node guard; native round accounting and strict token comparison. |
| | `native_models.py` | Supported models, pinned geometry, 40 GB memory planning, k-tile guard. |
| | `native_phases.py`, `native_scaling.py`, `native_throughput.py`, `scaling_analysis.py` | Accounting for native phase profiles and synthetic constant-batch scaling grids. |
| | `real_overlay.py` | Materializes the checked overlay for real-prompt runs with `git apply`. |
| Real-prompt engine | ★ `real_modes.py` | Async engine driver used by the 8B benchmark: boundary refill, inclusive EOS, timing/profile modes, overhead options. |
| | ★ `real_modes_sampling.py` | Sampler modes for that driver (staged rows, parallel CDF). |
| | `real_modes_selection.py`, `real_selection.py` | Sparse-selection variants; compaction of live rows (fixes an upstream crash on partially retired batches). |
| | `real_native.py`, `real_native_sampling.py` | Earlier (1.7B, P2.9) driver and sampler adapter. |
| | ★ `real_sampling.py` | Batched exact rejection using the actual warped p and q and explicit per-request random streams. |
| | `real_trace.py`, `real_profile.py`, `real_host.py` | Lossless target-probability traces; diagnostic timing spans; host-only variant (an optimization attempt that did not help). |
| Exactness & correctness | `real_exactness.py` | Pre-declared per-token probability gate (HF teacher). |
| | `native_gate2.py`, `native_gate2_reference.py`, `native_preservation.py` | Same-engine canonical-replay gate ("Gate 2", policy `NATIVE_FULL_PREFIX_TV_V1`). |
| | `path_conditioned.py`, `path_conditioned_v2.py`, `path_coverage.py`, `path_state.py`, `path_storage_projection.py` | Held-state comparison of `VERIFY` vs normal decoding on frozen live state. |
| | `pillar_controls.py`, `prefix_controls.py`, `bootstrap_factors.py`, `selection_repeat.py`, `target_gap.py`, `greedy_diagnostic.py` | Controls that traced the run-to-run probability shift to call shape. |
| Loop overhead | ★ `overhead_cdf.py` | Exact parallel token-order CDF for post-nucleus rows (one FP64 scan). |
| | `overhead_rows.py` | Selects sampling rows without a synchronous host-to-device upload. |
| | `overhead_audit.py` | Fixed-input oracle: runs original and optimized samplers on identical live inputs. |

### `scripts/`

| Topic | File(s) | What it does |
|---|---|---|
| Data & grading | `prepare_data.py`, `check_grader.py` | Cache datasets/tokenizers/1.7B weights (networked node); grader self-check. |
| | `gen_vllm.py`, `gen_hf.py` | Plain (non-speculative) generation; the 1.7B BF16 vLLM pilot defines the real-prompt cohort. |
| | `prepare_aligned_real_workload.py`, ★ `prepare_real_workload_8b.py` | Build the 1.7B / 8B workload JSON from the pilot (CPU only). |
| | `analyze_inflation.py`, `analyze_quality_smoke.py` | Phase 1 quality and length analyses. |
| HF emulation | `accept_online.py`, `analyze_online.py`, `overlap_offline.py`, `analyze_overlap.py`, `spec_generate.py` | Phase 1 acceptance (E[R]) measurements with emulated drafts. |
| | `bench_vllm.py`, `bench_components.py`, `backend_agreement.py`, `decision_ledger.py` | vLLM step timings, component microbenchmarks, HF-vs-vLLM agreement, scenario ledger. |
| 4-bit / Marlin | `quantize.py`, `densify.py` | GPTQ export (`quant` env); true BF16 reconstruction required by the Marlin gate. |
| | `check_marlin_draft.py`, `check_marlin_draft_v4.py` + `marlin_gate_worker{,_v4}.py` | Per-layer Marlin repack/reference gate; v4 (FP32 reference) is the one used for 8B. |
| | `diagnose_marlin_reference.py` | Probe that showed the 8B gate failure was in the BF16 reference, not the kernel. |
| SparseSpec integration | `build_sparsespec.py`, `sparsespec_kernel_smoke.py` | Offline SM80 build of SparseSpec and kernel gate. |
| | `check_sparsespec.py`, `sparsespec_check_worker.py`, `profile_sparsespec{,_worker}.py` | Native engine checks and phase profiles. |
| | `benchmark_native_scaling{,_worker}.py`, `analyze_native_scaling.py`, `benchmark_native_graph{,_worker}.py` | Synthetic batch × context grid; also produces the native kernel gate the 8B benchmark requires. |
| | `native_model_readiness.py`, `benchmark_aligned_w4{,_v4}.py`, `aligned_w4_worker{,_v4}.py` | 8B memory inventory; synthetic three-arm 4-bit integration runs. |
| | ★ `run_isolated_jit.py` | Wraps any controller so each output directory gets a private FlashInfer JIT cache. |
| Real-prompt benchmark | ★ `benchmark_real_8b.py` + ★ `real_8b_worker.py` | Qwen3-8B four-arm real-prompt benchmark (the headline). |
| | `benchmark_aligned_real{,_modes}.py` + `aligned_real{,_modes}_worker.py` | Qwen3-1.7B real-prompt runs (k = 8). |
| | `benchmark_real_host.py`, `real_host_worker.py` | Host-only optimization attempt (no gain). |
| Exactness & correctness | `check_aligned_real_exactness.py` | HF BF16 teacher forcing at every emitted prefix (gate failed for all arms). |
| | `check_native_preservation.py`, `native_preservation_worker.py` | Same-engine canonical replay gate (failed for all arms). |
| | `diagnose_path_conditioned{,_v2,_v3}.py` + `path_conditioned{,_v2,_v3}_worker.py` | Held-state comparison (v3 is the Qwen3-8B run). |
| | `diagnose_pillar_verify.py`, `diagnose_pillar_bootstrap.py`, `diagnose_sparse_variability.py`, `diagnose_real_target.py`, `diagnose_native_greedy.py` (+ workers), `probe_native_greedy_control.py`, `repro_real_selection.py` | Diagnostics behind the correctness section of the long report. |
| | `check_real_modes_parity.py`, `check_real_host_parity.py`, `compare_overhead_records.py` | Strict seeded replay and same-seed trajectory comparison. |
| Loop overhead | `check_overhead_cdf.py`, ★ `audit_overhead_live.py` | Fixed-input CUDA parity of the parallel CDF; live fixed-input sampler oracle. |
| | `profile_overhead_variants.py`, `profile_sampling_8b.py`, `summarize_overhead.py`, `analyze_real_components.py` | Profiles of original / fold-only / combined loops and sampler kernels. |
| Reports | ★ `report_integrated_8b.py`, `summarize_astra_trials.py`, `paired_overhead_rates.py` | Rebuild the four-arm report and the before/after overhead table from run directories. |
| Site-specific | `hqsub.sh` | Submits one job to the authors' HyperQueue GPU lane. Not portable; see below. |

## Relation to upstream SparseSpec

The upstream tree in `third_party/` is never edited. Changes reach the engine in three ways:

1. **Implementation patch, applied to a copy.** `third_party_patches/sparsespec_aligned_w4_impl.patch`
   adds `serve/model/w4_draft.py` (byte-identical to `qspec/w4_draft.py`) and small hooks in
   `serve/run.py` and `serve/scheduler/scheduler.py` that route `DRAFT` iterations to 4-bit weights.
   `qspec/w4_overlay.py` regenerates the patch from source and refuses to run if it differs from the
   committed file. `qspec/real_overlay.py` copies upstream `serve/` into `<out>/source_overlay/`, applies
   the patch with `git apply`, records SHA-256 hashes, and the worker puts that overlay first on
   `PYTHONPATH`.
2. **Runtime assignments.** `sparsespec_pillar_capacity_512k.patch` documents raising two index-buffer
   capacities from 128k/256k to 512k entries (upstream overflows without a bounds check at batch 8 ×
   16k tokens). Workers apply it as class-constant assignments before any metadata or CUDA graph exists.
3. **In-process monkeypatches** inside the dedicated worker process only: `qspec/full_draft_cache.py`
   (full-attention drafts for `w4_full`), `qspec/real_selection.py` (fix for an upstream crash when
   finished requests leave uninitialized selection rows), and the sampler modes in
   `qspec/real_modes_sampling.py`.

`sparsespec_aligned_w4_contract.patch` is a historical interface scaffold whose entry points raise
`NotImplementedError`; never apply it. Every run's `plan.json` fingerprints the patches and all
relevant source files, and a changed source refuses to resume into an old output directory.

## Setup

**Hardware and system.** One NVIDIA A100 (SM80; the kernel gate requires compute capability 8.0),
40 GB was used throughout. A CUDA 12.x toolkit (12.8 was used) and GCC (`gcc-14` preferred, else
`gcc`) for JIT builds. Linux, Python 3.12, [uv](https://docs.astral.sh/uv/). Builds are capped at
three CPU threads by `qspec/sparsespec_build.py`. GPU entry points refuse to run on a host whose name
contains `login`. Plan for roughly 10 GB per quantized 8B checkpoint and 3–4 GB for the 8B Marlin
gate artifacts, plus model weights.

**Directory layout (important).** The code resolves a *project directory* as two levels above
`qspec/generation.py` (`PROJECT = Path(__file__).resolve().parents[2]`). It expects the repository to
be checked out as `<project>/code` and reads or writes these siblings:

```
<project>/
  code/          this repository (several paths are hard-coded as <project>/code/...)
  hf_cache/      HF_HOME: hub snapshots, prepared datasets, qspec_manifest.json (pinned revisions)
  models/        quantized checkpoints, e.g. models/Qwen3-8B/gptq-w4g128/{packed,dense,dense_bf16}
  build_cache/   SparseSpec/FlashInfer JIT caches
  results/       every run's output directory
```

Run all commands from `<project>/`. A checkout under another name still takes the SparseSpec Python,
`third_party/` and patch paths from `<project>/code`.

**Environments.** From `<project>/`, `uv sync --project code/envs/<name>` for each of:
`hf` (Transformers 4.57, torch 2.9; CPU controllers, tests, HF references), `vllm` (vLLM 0.12;
plain generation), `quant` (llm-compressor; GPTQ export), `sparsespec` (torch 2.9, vLLM 0.12,
RMM 25.10; the engine). Prepare `sparsespec` with `--no-build`, then let `build_sparsespec.py`
install the FlashInfer fork offline; afterwards call `code/envs/sparsespec/.venv/bin/python` directly
(or `uv run --no-sync`) so uv does not replace the fork.

**Upstream sources.** Clone into `code/third_party/` at these commits (checked before every build):

| Directory | Source | Commit |
|---|---|---|
| `SparseSpec` | github.com/sspec-project/SparseSpec | `5c9616c9af109ecec0fdf193221d3f5be6f05922` |
| `SparseSpec/3rdparty/raft` | RAFT submodule (25.10) | `c12777506b609275681b95fb147d8625fc452345` |
| `flashinfer-ai` | FlashInfer fork used by SparseSpec (github.com/happierpig/flashinfer-ai) | `fd1c44a4f76431e019f796ba561c786edf5e8e7f` |

Then build on a GPU node following `docs/sparsespec_build.md`
(`code/scripts/build_sparsespec.py --dry-run` is safe anywhere; the real build writes `kernel_gate.json`
and `DONE`).

**Models and data.**

| Item | Identifier | How it is produced |
|---|---|---|
| Base model, small | `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `scripts/prepare_data.py` |
| Base model, large | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` | Must be cached in `hf_cache` and listed in `qspec_manifest.json`; `prepare_data.py` pins only 0.6B/1.7B, so add it by hand |
| Benchmarks | `HuggingFaceH4/MATH-500`, `HuggingFaceH4/aime_2024`, `opencompass/AIME2025` (pinned revisions) | `scripts/prepare_data.py` |
| 4-bit draft weights | GPTQ w4g128, 256 calibration samples from `HuggingFaceH4/ultrachat_200k`, seed 0 | `scripts/quantize.py --model Qwen/Qwen3-8B --setting gptq-w4g128 --out models`, then `scripts/densify.py --model Qwen/Qwen3-8B --setting gptq-w4g128` |
| Marlin proof manifest | `results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json` | `scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-8B --layers all --rows 8,16,32` (GPU) |
| Native kernel gate | `results/P2/native_scaling_small_8b_m70_p28/capacity_kernel_gate/result.json` | `scripts/benchmark_native_scaling.py` command in `docs/qwen3_8b_readiness.md` (GPU) |
| 8B workload | `results/P2/real_workload_8b/workload.json` | `scripts/prepare_real_workload_8b.py` (CPU), from the 1.7B vLLM pilot in `results/A/pilot_vllm_bf16` (`docs/generation.md`) |

A copy of the 8B workload file is in `results_summary/report_inputs/workload_8b.json`, so the pilot
generation step can be skipped by placing it at the path above. The Marlin proof manifest and the native
kernel gate point at artifacts that must be regenerated on your GPU.

## Reproducing the main results

**Running without the authors' cluster.** `scripts/hqsub.sh <name> <env> <cpus> -- <script> <args>`
is a thin wrapper around a HyperQueue submission on the authors' cluster with an absolute project path.
To run elsewhere, allocate one A100 by any means and execute the same thing directly:

```sh
cd <project>
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 \
       PATH=$PWD/code/envs/sparsespec/.venv/bin:$PATH
RUN="uv run --project code/envs/hf python code/scripts/run_isolated_jit.py --"
```

The controller runs in the `hf` environment and launches one GPU worker per arm with the
`sparsespec` Python. Each completed arm is a checkpoint. `--max-seconds` (300–2800, default 2700)
bounds one invocation; when the next arm will not fit, the controller writes `PAUSED.json` and exits,
and **re-running the identical command resumes**. `--arm-seconds` (300–2300) is a hard engine-time
limit per arm; exceeding it fails the arm. A changed command or source is refused for an existing
output directory; use a fresh `--out`.

**Four-arm benchmark, Qwen3-8B** (the headline table; these are the commands that were run):

```sh
OPT="--stage-rows --parallel-cdf --fold-stall --timing-only --max-seconds 2800"
ARMS="--arms bf16_full,bf16_sparse,w4_sparse,w4_full"
$RUN code/scripts/benchmark_real_8b.py --batches 8  $ARMS --diagnostic-cap 4096 --arm-seconds 850  $OPT --out results/P3_astra/integrated_4096_b8_r1
$RUN code/scripts/benchmark_real_8b.py --batches 16 $ARMS --diagnostic-cap 4096 --arm-seconds 650  $OPT --out results/P3_astra/integrated_4096_b16_r1
$RUN code/scripts/benchmark_real_8b.py --batches 8  $ARMS --diagnostic-cap 8192 --arm-seconds 1700 $OPT --out results/P3_astra/integrated_8192_b8_r1
```

Use `_r2` output directories for a second repeat. `--arms` takes a comma-separated list; omitting it
runs the original three arms (no `w4_full`). Without the three optimization flags the engine runs
the original, unoptimized loop. Omit `--timing-only` for an instrumented run (per-token target
probabilities and draft-probability checks; slower, not for throughput claims). `--batches` accepts
8, 16 or 32; `--k` defaults to 4.

**Context-share sweep.** Vary `--budget-ratio` (default 0.05) and optionally `--min-budget` (default
128) for the sparse arms. The published sweep ran on the original engine, batch 8, one run each:

```sh
$RUN code/scripts/benchmark_real_8b.py --batches 8 --diagnostic-cap 4096 --timing-only \
     --arms bf16_sparse,w4_sparse --budget-ratio 0.20 --out results/P3/real_8b_budget0p20_cap4096_timing_b8_r1
```

Ratios 0.10, 0.20, 0.40 were run at cap 4096 and 0.20 at cap 8192; ratios use the base-model run of the
same cap as denominator. The planner rejects a budget that would reach the native 6,144-token
selection buffer at the longest context.

**Fixed-input sampler oracle.** Re-runs the optimized engine at a 64-token cap with an independent
original sampler checking every round on the same live logits:

```sh
$RUN code/scripts/audit_overhead_live.py --arm w4_full \
     --source-plan results/P3_astra/integrated_4096_b8_r1/plan.json --out results/P3_astra/integrated_oracle_w4full
```

`--arm w4_sparse` (the default) checks the combined draft. Each unit writes `audit.json` with
`status: PASS` and counts of accepted proposals, corrections and bonuses. The standalone CUDA test of
the parallel CDF is `scripts/check_overhead_cdf.py --out <dir>` (GPU, writes `result.json`).

**Where outputs land.** Each `--out` directory holds `plan.json` (frozen configuration and source
fingerprints), `real_summary.json` / `real_summary.md` (per-arm all-slot and scored tokens/s, E[R],
accuracy, ratio to `bf16_full`), `DONE` / `PAUSED.json` / `FAILED.json`, `jit_isolation*.json`, the
`source_overlay/`, and one `b<batch>_<arm>/` directory per arm with `result.json`, `records.jsonl`
(per-answer grades), `rounds.jsonl`, `iterations.jsonl` (per-iteration phase timings) and `worker.log`.

**Summaries.** `python3 code/scripts/report_integrated_8b.py` rebuilds
`results/P3_astra/integrated_report.md` from the five four-arm cohorts and the oracle;
`python3 code/scripts/summarize_astra_trials.py` writes `results/P3_astra/trials.json` (before/after
optimization). Both hard-code the authors' run directory names, and `report_integrated_8b.py` also
hard-codes which arms were re-measured after a scheduler restart; adapt those constants for new runs.

**Qwen3-1.7B** real-prompt runs use `scripts/benchmark_aligned_real.py` (k = 8); see
`docs/aligned_real_execution.md`.

## Guide to docs

| Note | Subject |
|---|---|
| `data_and_grading.md` | Preparing pinned datasets/tokenizers and the grader checks. |
| `generation.md` | Plain vLLM/HF generation and the pilot that defines the real-prompt cohort. |
| `inflation.md` | Phase 1 analysis of answer-length inflation with 4-bit weights used directly. |
| `quality_smoke.md` | Quality smoke-test analysis (detects glaring regressions only). |
| `sparsespec_build.md` | Pinned SM80 build of SparseSpec and its kernel gate. |
| `sparsespec_checks.md` | Native engine checks: speculative vs dense, greedy token comparison. |
| `greedy_diagnostic.md` | Replays of greedy divergences between speculative and dense paths. |
| `native_phases.md` | Per-phase profile of the native engine. |
| `native_scaling.md` | Synthetic batch × context scaling grid with graphs and async scheduling. |
| `native_scaling_analysis.md` | Independent CPU audit of that grid and the k+2 round accounting. |
| `native_graph_throughput.md` | Graph/async throughput variant on A100. |
| `E1_w4_draft_design.md` | Original design and effort estimate for 4-bit drafts inside SparseSpec. |
| `P2_w4_engine_recommendation.md` | Decision to extend native SparseSpec rather than write a new engine. |
| `P2_aligned_w4_integration.md` | Interface contract (the historical contract patch). |
| `aligned_w4_runner.md` | The implemented 4-bit draft prototype and its patch. |
| `marlin_draft_gate.md` | Marlin ABI, repack and per-projection gate. |
| `marlin_reference_v4_proposal.md` | Why the 8B gate needed an FP32 reference (proposal). |
| `marlin_reference_v4.md` | The approved v4 gate and its command. |
| `w4_manifest_versions.md` | Loader accepting legacy (1.7B) and v4 (8B) proof manifests. |
| `qwen3_8b_readiness.md` | Qwen3-8B memory plan, the k = 8 tile problem, and the 8B preparation commands. |
| `aligned_real_workload.md` | Real-prompt cohort, filler and refill accounting rules. |
| `aligned_real_execution.md` | Real-prompt execution for Qwen3-1.7B. |
| `w4_full_and_loop_overhead.md` | The 4-bit full-attention draft and the sampling-loop optimizations (newest work). |

The notes were written during development (some call gates "pending" that later ran) and use the
`hqsub.sh` wrapper. `report/` is authoritative. The newest work (the `w4_full` arm and the loop optimizations) is described in
`docs/w4_full_and_loop_overhead.md`.

## Tests

`tests/` holds 46 files (543 tests, all passing at the time of writing, in about one minute) that run on CPU in the `hf` environment: exact
sampling identities, grading, workload and filler accounting, memory planners, Marlin layout and proof
validation, overlay/patch identity, the `w4_full` cache transform, sampler modes, the parallel CDF and
fold logic against the original code paths, and the CPU parts of every diagnostic. Several tests read
upstream source text, so `code/third_party/SparseSpec` must be present. No test needs a GPU or model
weights; GPU behaviour is covered only by the gate scripts above.

```sh
cd <project>
OMP_NUM_THREADS=2 uv run --project code/envs/hf pytest code/tests -q
```

## Known limitations and open items

- **Throughput definition.** Rankings hold for a continuously full batch counting filler tokens. On
  scored tokens only, batch 16 at 4,096 tokens is a tie (`w4_sparse` 1.192×/1.181×, `w4_full`
  1.194×/1.193×), and at batch 8 `w4_sparse` finished the scored cohort sooner despite lower all-slot
  throughput.
- **Statistics.** Two runs at 4,096 tokens, one at 8,192, one per context-share point. Before/after
  optimization runs were not interleaved on a verified common physical GPU.
- **Context share.** The 20 % gain (+3.3 % / +2.0 %) is from single runs on the original engine; the
  1.35× figure for the optimized engine is a projection. 40 % was tried only at 4,096 tokens.
- **Correctness.** Both reference tests failed for all tested arms including the base model; the
  held-state result shows call-shape sensitivity, not a speculation error, but distribution
  equivalence to token-by-token decoding is not established. Headline runs are timing-only. A run
  of the best two configurations with per-token checks has not been done.
- **Quality.** Capped grades only (19–25 of 60 correct at 4,096 tokens); no equivalence test.
- **Memory.** Batch 16 at 8,192 tokens exceeds the reserved KV pool (135,168 pages needed, 72,654
  available). Batch 4 at 16,384 tokens should fit (66,560 pages) but is untested.
- **Not measured.** k = 8 on Qwen3-8B (rejected by the planner); `w4_full` on Qwen3-1.7B in the engine;
  Qwen3-1.7B with the optimized loop. Weights below 4 bits are unsupported by the Marlin path.
- **Mixed engines.** The long report's first-figure 4-bit step times come from vLLM, not SparseSpec.
- **Portability.** `<project>/code` paths, the `login` hostname guard, the 3-CPU build cap, the
  HyperQueue wrapper and the hard-coded run lists in the report scripts are site-specific.

## For AI agents

Read in this order:

1. This README, then `report/collaborator_report.pdf` (method and results) and `report/results_report_v3.tex`
   (authoritative numbers and caveats); `results_summary/` holds the underlying per-run summaries.
2. `qspec/spec.py` (the algorithm) and `qspec/real_sampling.py` (its batched engine form).
3. `scripts/benchmark_real_8b.py` (plan, arms, flags, resume rules) and `scripts/real_8b_worker.py`.
4. `qspec/real_modes.py` and `qspec/real_modes_sampling.py` (the engine loop and the optimizations).
5. `qspec/w4_draft.py`, `qspec/full_draft_cache.py`, `qspec/real_overlay.py` (how drafts enter SparseSpec).
6. `qspec/generation.py` for `PROJECT` path resolution, and `docs/qwen3_8b_readiness.md` for the 8B setup.

Ground rules that the code enforces and that you should respect: never edit `third_party/`; never
reuse an output directory after changing code or flags; do not loosen a failed gate's tolerance; treat
CPU tests as necessary but not sufficient, since the gate scripts are the only GPU evidence.
