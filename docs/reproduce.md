# Reproducing the poster's measurements

This guide assumes [`setup.md`](setup.md) is done. Run every command from the project directory that
contains `code/`. Define two shortcuts first:

```sh
export HF_HOME=$PWD/hf_cache TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 \
       PATH=$PWD/code/envs/sparsespec/.venv/bin:$PATH
RUN="uv run --project code/envs/hf python code/scripts/run_isolated_jit.py --"
```

`quantize.py` loads the model from the cache's default revision and downloads its calibration text
(`HuggingFaceH4/ultrachat_200k`, split `train_sft`; we did not record its revision). To make sure it
quantizes the pinned model and not a newer upload, fetch the calibration text first and then work offline:

```sh
uv run --project code/envs/quant python -c "from datasets import load_dataset; load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft')"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

`run_isolated_jit.py` gives each run its own kernel build cache, so that two runs cannot share a
half-written compiled kernel.

## 1. Prepare the inputs (once per GPU type)

A run is refused unless its proof files exist. The paths below are the ones
`experiments/poster/plan.py` expects.

**4-bit weights** (GPTQ, groups of 128, 256 calibration samples), then a 16-bit reconstruction of them
that the kernel proof compares against:

```sh
uv run --project code/envs/quant python code/scripts/quantize.py --model Qwen/Qwen3-8B --setting gptq-w4g128 --out models
uv run --project code/envs/quant python code/scripts/densify.py  --model Qwen/Qwen3-8B --setting gptq-w4g128
```

**Proof that the 4-bit kernel computes what the weights say**, layer by layer, for every batch size that
will be run. For Qwen3-8B the proof script first requires four small files from our development runs, which
record why it compares against a 32-bit reference; copy them into place
(`experiments/poster/data/proof_prerequisites/README.md` explains them):

```sh
cp -r code/experiments/poster/data/proof_prerequisites/results .
```
 The grid uses one proof for batch sizes 8, 16 and 32, and separate ones for 4 and 24:

```sh
$RUN code/scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-8B --layers all --rows 8,16,32 --out results/proofs/marlin_8b     --max-seconds 2700
$RUN code/scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-8B --layers all --rows 4       --out results/proofs/marlin_8b_b4  --max-seconds 2700
$RUN code/scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-8B --layers all --rows 24      --out results/proofs/marlin_8b_b24 --max-seconds 2700
```

**Proof that the attention kernels are correct at each draft length** `k` (the verification pass scores
`k + 1` positions per request, and the kernel is compiled for that layout):

```sh
for K in 2 3 4 6 7; do
  $RUN code/scripts/benchmark_native_scaling.py --model Qwen/Qwen3-8B --batches 4 --contexts 2048 --k $K \
       --unit capacity_kernel_gate --max-seconds 2700 --out results/proofs/native_8b_k$K
done
```

Draft length 8 is not available for Qwen3-8B: the upstream score kernel uses a 32-row tile, and `k = 8`
needs 36 rows. The planner rejects it.

`plan.py` reads all proofs from `results/proofs/` (or `$QSPEC_PROOFS`), under the folder names used above.

**Workload files** fix the 60 requests (30 problems, two seeds) and their order; the Qwen3-8B workload with
answers up to 16,384 tokens has 30 requests (one seed). They are committed in
`experiments/poster/data/workloads/` and `plan.py` uses them directly. They are our original files with the
absolute paths of our cluster removed and the fingerprint recomputed; the original fingerprint is kept in the
field `original_fingerprint`. They were built from a plain vLLM run by
`archive/scripts/prepare_aligned_real_workload.py` (Qwen3-1.7B) and `scripts/prepare_real_workload_8b.py`.

Qwen3-1.7B needs the same steps: quantize and densify with `--model Qwen/Qwen3-1.7B`, then

```sh
$RUN code/scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-1.7B --layers all --rows 8,16 --out results/proofs/marlin_1p7b --max-seconds 2700
for K in 4 6; do
  $RUN code/scripts/benchmark_native_scaling.py --model Qwen/Qwen3-1.7B --batches 4 --contexts 2048 --k $K --k-sweep-cell '' \
       --unit capacity_kernel_gate --max-seconds 2700 --out results/proofs/native_1p7b_k$K
done
```

Our own Qwen3-1.7B 4-bit proof was written by the earlier script `check_marlin_draft.py` (now in `archive/`);
the command above is its current equivalent and was not rerun for this release.

## 2. Plan and check the grid (no GPU)

```sh
PY="uv run --project code/envs/hf python"
$PY code/experiments/poster/plan.py                  # writes results/poster_grid/jobs.json
$PY code/experiments/poster/dryrun.py 8b_b8_c8192    # validates proofs, memory plan and arguments of these runs
```

Without an argument `dryrun.py` checks every planned run. Each check hashes the proof files it needs and
takes a few minutes.

The plan has 304 timing runs and 45 instrumented runs. Ten of the timing runs (Qwen3-1.7B at batch 16 with
answers up to 16,384 tokens) do not fit in memory and end as "not measured"; 294 are measured.

## 3. Run

```sh
bash code/experiments/poster/run_all.sh 8b_b8_c8192_r1_base 8b_b8_c8192_r1_q4_sparse20_k7   # the headline pair: about 1 hour
bash code/experiments/poster/run_all.sh 8b_b8_c8192    # the headline workload, 32 runs: about 10 GPU-hours
bash code/experiments/poster/run_all.sh                # everything: about 100 GPU-hours
```

Each job is one invocation of `scripts/benchmark_real_8b.py`, whose controller gives the run a budget of 2,800 seconds
(47 minutes); most took 15 to 25 minutes including model loading. For sparse drafts the job then runs a
separate validation of that run (section 5), which is not included in that limit. Finished jobs are skipped,
so the command can be restarted. `run_all.sh` prints how many jobs failed and exits with a non-zero status
if any did. The GPU-hour figures in this guide are estimates from the durations of our own jobs. With HyperQueue, `submit_hyperqueue.py` submits the same jobs in parallel.

One run directory holds `plan.json` (frozen configuration and source hashes), `DONE`, and a folder
`b<batch>_<setting>/` with `result.json` (tokens per second, tokens per round), `records.jsonl` (every
answer with its grade), `rounds.jsonl` and `iterations.jsonl` (per-iteration timings).

A run directory is tied to the exact command and source files that created it. After changing code or
flags, use a new output directory; the engine refuses to resume into an old one.

## 4. Build the table and the figures

```sh
$PY code/experiments/poster/build_table.py     # results/poster_grid/grid.csv
$PY code/experiments/poster/accuracy.py results/poster_grid/grid.csv      # results/poster_grid/accuracy.json
```

`build_table.py` prints how many rows were measured. After a partial run, such as the headline pair, the
table holds only those runs; a speedup needs the full model's run of the same batch size, answer length
and repeat. The check "two repeats give identical tokens" needs both repeats, and panel 1 needs the
instrumented runs, so both stay empty for a single pair.

To plot your own table once the whole grid is measured (the figure script needs all 15 workloads and fails
on a partial table; panel 5's second group always uses the committed `switching_gate.json`):

```sh
uv run --no-project --with matplotlib --with numpy python code/poster/make_figures.py results/poster_grid/grid.csv \
    --accuracy results/poster_grid/accuracy.json --out /tmp/figures
```

## 5. What is validated on every run

- **Full model and 4-bit draft with full attention.** The two repeats of a run must produce identical
  tokens for every request. Table column `validation` reads `repeat pair token-equal: PASS`.
- **Drafts with sparse attention.** `scripts/trace_sparse_replay.py` reruns 16 rounds with full recording,
  a CPU program replays every accept and reject decision from the recorded probabilities, and four stored
  verification states are recomputed with ordinary decoding and compared bit for bit.
- **Instrumented runs.** The sort-free sampler is compared against the sorted reference on every row.

All 294 measured runs of the committed table passed. [`correctness.md`](correctness.md) explains what
these checks do and do not establish.

## Settings of a run

| Poster name | `--arms` value | Draft |
|---|---|---|
| full model | `bf16_full` | none (plain decoding) |
| 4-bit weights | `w4_full` | 4-bit weights, full attention |
| sparse attention | `bf16_sparse` | 16-bit weights, attention over 20% of the context (`--budget-ratio .2`) |
| 4-bit + sparse | `w4_sparse` | both |

Other flags used for every run: `--timing-only` (no per-token probability recording),
`--refill-chunk-per-event` (new requests are loaded the same way for every setting), and the three loop
optimizations `--stage-rows --parallel-cdf --fold-stall`. Sampling is fixed by the workload file:
temperature 0.6, top-k 20, top-p 0.95.
