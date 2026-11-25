# Data management

Every top-level entry of this repository is in exactly one of three categories.

## git-tracked

| Path | What |
|---|---|
| `qspec/`, `scripts/`, `tests/` | Library, entry points, CPU tests. |
| `docs/` | Design notes. |
| `envs/` | uv projects and lockfiles for the four environments. |
| `third_party_patches/` | Patches describing our changes to SparseSpec. |
| `report/` | Reports (PDF and LaTeX), figures, figure scripts. |
| `results_summary/` | Small per-run summaries quoted by the reports. |
| `README.md`, `DATA_MANAGEMENT.md`, `pyproject.toml`, `.gitignore` | Repository metadata. |

## Kept outside git (bulk, off-cluster backup on request)

These live beside the repository in the project directory, not inside it.

| Path | Why |
|---|---|
| `<project>/results/` | Raw run directories: ledgers, iteration timings, probability traces (hundreds of GB). |
| `<project>/models/` | Quantized checkpoints (about 10 GB per Qwen3-8B setting); regenerable with `scripts/quantize.py`. |

## local-only (regenerable)

| Path | Why |
|---|---|
| `third_party/` | Upstream SparseSpec and FlashInfer clones at pinned commits (see README, Setup). |
| `envs/*/.venv/`, `.venv/`, `*.egg-info/`, `__pycache__/` | Rebuilt from lockfiles. |
| `<project>/hf_cache/`, `<project>/build_cache/` | Model/dataset downloads and JIT build caches. |
