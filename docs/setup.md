# Setup

Level 1 of the verification (README) needs none of this. This guide is for running the engine on a GPU.

## Requirements

- One NVIDIA A100 (40 GB was used throughout). The kernel build requires compute capability 8.0.
- A CUDA 12 toolkit (12.8 was used) and GCC (`gcc-14` preferred).
- Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/).
- Disk: about 10 GB per quantized Qwen3-8B checkpoint, 3 to 4 GB of kernel proof files, plus model weights.

GPU entry points refuse to start on a host whose name contains `login`.

## Directory layout

The code expects to be checked out as a folder named `code` inside a *project directory*, and it reads and
writes sibling folders of `code`. Several paths are hard-coded as `<project>/code/...`.

```sh
mkdir qspec-project && cd qspec-project
git clone https://github.com/demiranda-gabriel/quantizedSparseSpec.git code
```

```
qspec-project/
  code/          this repository
  hf_cache/      Hugging Face cache: model snapshots, datasets, pinned revisions
  models/        quantized checkpoints
  build_cache/   compiled kernels
  results/       one output directory per run
```

Run every command below from `qspec-project/`.

## Python environments

Four pinned environments live in `code/envs/`. Create them with `uv sync --project code/envs/<name>`.

| Name | Used for |
|---|---|
| `hf` | Tests, data preparation, and the controller process of every run (Transformers 4.57, torch 2.9). |
| `sparsespec` | The engine workers (torch 2.9, vLLM 0.12, RMM 25.10). |
| `quant` | Producing the 4-bit weights (llm-compressor). |
| `vllm` | Plain generation with vLLM 0.12, used once to define the workload. |

Create `sparsespec` with `uv sync --no-build`, then let `build_sparsespec.py` (below) install the FlashInfer
fork into it. Afterwards call `code/envs/sparsespec/.venv/bin/python` directly, or `uv run --no-sync`, so
that uv does not replace the fork with the stock package.

## Upstream engine sources

Clone these into `code/third_party/` at exactly these commits. They are checked before every build and run.

| Directory | Source | Commit |
|---|---|---|
| `SparseSpec` | github.com/sspec-project/SparseSpec | `5c9616c9af109ecec0fdf193221d3f5be6f05922` |
| `SparseSpec/3rdparty/raft` | its RAFT submodule (25.10) | `c12777506b609275681b95fb147d8625fc452345` |
| `flashinfer-ai` | github.com/happierpig/flashinfer-ai (the FlashInfer fork SparseSpec uses) | `fd1c44a4f76431e019f796ba561c786edf5e8e7f` |

Do not edit `third_party/`. Our changes to SparseSpec are in `code/third_party_patches/` and are applied to a
private copy inside each run's output directory.

Build the engine on a GPU node:

```sh
uv run --project code/envs/hf python code/scripts/build_sparsespec.py --dry-run --out results/build/preflight   # safe anywhere
uv run --project code/envs/hf python code/scripts/build_sparsespec.py --max-jobs 3 --out results/build/sm80     # GPU node
```

The real build writes `kernel_gate.json` and `DONE`. Details are in `docs/notes/sparsespec_build.md`.

## Models and data

```sh
uv run --project code/envs/hf python code/scripts/prepare_data.py --out results/data
```

This downloads and pins Qwen3-1.7B and the three benchmarks (MATH-500, AIME 2024, AIME 2025).

| Item | Identifier |
|---|---|
| Small model | `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Large model | `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218` |

`prepare_data.py` pins only the small models. Qwen3-8B has to be downloaded into `hf_cache/` and added to
`hf_cache/qspec_manifest.json` by hand; `docs/notes/qwen3_8b_readiness.md` gives the steps.

## What comes next

The 4-bit weights, the kernel proofs and the workload files are described in
[`reproduce.md`](reproduce.md), together with the commands that run the grid.
