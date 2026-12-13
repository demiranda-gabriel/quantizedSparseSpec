# Data management

Every top-level entry of this repository is in exactly one of three categories.

## git-tracked

| Path | What |
|---|---|
| `qspec/`, `scripts/`, `tests/` | Library, entry points, CPU tests. |
| `experiments/poster/` | The measurement grid behind the poster: plan, runners, table builder, verification script, and the committed data (results table, accuracy, workloads). |
| `poster/` | Poster source, figures, figure script, fonts and theme. |
| `report/` | Final report: PDF, LaTeX source and bibliography, figure script, figures and `report_values.json`. |
| `docs/` | Method, correctness, setup and reproduction guides; engineering notes. |
| `envs/` | uv projects and lock files for the four environments. |
| `third_party_patches/` | Patches describing our changes to SparseSpec. |
| `archive/` | Exploration code, earlier reports and their result summaries. |
| `README.md`, `LICENSE`, `THIRD_PARTY.md`, `DATA_MANAGEMENT.md`, `pyproject.toml`, `.gitignore` | Repository metadata. |

## Kept outside git (bulk)

These live beside the repository in the project directory, not inside it.

| Path | Why |
|---|---|
| `<project>/results/` | Raw run directories: per-round ledgers, iteration timings, every answer. |
| `<project>/models/` | Quantized checkpoints (about 10 GB per Qwen3-8B setting); regenerable with `scripts/quantize.py`. |

## local-only (regenerable)

| Path | Why |
|---|---|
| `third_party/` | Upstream SparseSpec and FlashInfer clones at pinned commits (see `docs/setup.md`). |
| `envs/*/.venv/`, `.venv/`, `*.egg-info/`, `__pycache__/` | Rebuilt from lock files. |
| `<project>/hf_cache/`, `<project>/build_cache/` | Model and dataset downloads, compiled-kernel caches. |
