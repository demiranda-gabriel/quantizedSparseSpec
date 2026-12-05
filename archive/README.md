# Archive: exploration code that the poster results do not use

Everything here was written and run during the project, but none of it is executed by the
pipeline that produced the poster (`experiments/poster/`). It is kept as a record of what was
tried, including the negative results that the poster reports.

| Folder | Contents |
|---|---|
| `qspec_archive/` | 27 library modules: Hugging Face emulations of the drafts, the on-the-fly adaptive controller, reference-test diagnostics, path-conditioned variants, cost models. |
| `scripts/` | 79 entry points for those experiments, plus the launchers of two earlier measurement rounds (`p6_campaign/`, `p7_campaign/`). |
| `tests/` | CPU tests for the archived modules. |
| `docs/` | Design notes for the archived experiments. |
| `reports/` | Earlier internal reports. Their numbers are superseded by the poster. |
| `results_summary/` | Small result summaries quoted by those reports. |

## What was concluded

- **Switching the draft while a workload runs is not worth building** (`qspec_archive/adaptive*.py`,
  `scripts/benchmark_adaptive.py`, `scripts/p6_campaign/`). A real controller gained 0.4% over the best
  fixed draft and a controller with perfect foresight 1.3%, against a bar of 5%. This is the second
  group of bars in poster panel 5; its data are in `results_summary/p6_20261128/e3_gate.json`.
- **Reference tests against other implementations were inconclusive** (`qspec_archive/p7_ref.py`,
  `scripts/p7_ref_*.py`). In 16-bit arithmetic the full model's own probabilities depend on the
  shape of the call that computes them, so token-level agreement with Hugging Face or vLLM is not
  attainable even for the unmodified model. See `docs/correctness.md` in the repository root.
- **Hugging Face emulation of the drafts** (`qspec_archive/drafts.py`, `sparse_attn.py`, `offline.py`)
  was the first prototype; the engine implementation in `qspec/` replaced it.

## Status

The archived modules import the maintained package (`qspec`) and each other (`qspec_archive`).
Run their tests with `pytest archive/tests` from the repository root: 181 of 216 pass in place. The
other 35 look for scripts and engine sources at their locations before the split and fail with
`FileNotFoundError`; they were not rewritten. The archived *scripts* were
last run at git tag `poster-runs`, where they sit in `scripts/` next to the scripts they call;
check out that tag to rerun one of them.
