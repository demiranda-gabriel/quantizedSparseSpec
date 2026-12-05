# The measurement grid behind the poster

Everything the poster reports comes from one grid of runs: 4 settings (full model and three drafts) ×
draft lengths 2 to 7 × 15 workloads of Qwen3-8B and 3 of Qwen3-1.7B × 2 repeats, on one NVIDIA A100.

| File | Role | Needs |
|---|---|---|
| `verify.py` | Recomputes the speed and accuracy numbers of the poster from `data/` and compares | nothing (Python 3.8+) |
| `plan.py` | Writes the list of runs, `jobs.json` | CPU |
| `dryrun.py` | Validates every planned run without a GPU | CPU, setup done |
| `run_job.sh` | Runs one job and its validation | one A100 |
| `run_all.sh` | Runs all jobs, or those matching a name prefix, one after another | one A100 |
| `submit_hyperqueue.py` | Submits the jobs to a HyperQueue server (our cluster) | HyperQueue |
| `build_table.py` | Builds `grid.csv` from finished runs; its docstring defines the columns | CPU |
| `accuracy.py` | Counts correct answers per run into `accuracy.json` | CPU |

## Committed data (`data/`)

| File | Contents |
|---|---|
| `grid.csv` | One row per run: 304 planned, 294 measured. Speed, tokens per round, step times, validation result. |
| `accuracy.json` | Graded answers per run: number scored, correct, and cut off at the answer limit. |
| `switching_gate.json` | Panel 5, second group: gain of switching the draft while a workload runs, per run, with the upper limit of a controller with perfect foresight. Measured on 28 November with the earlier engine version. |
| `profile_checks.json` | Reference checks of the 45 instrumented runs. |
| `jobs_as_run.json` | The exact job list that produced `grid.csv`, with every command line. Paths start with `code_p8_run/`, the name of our pinned checkout of git tag `poster-runs`. |
| `workloads/*.json` | The frozen request lists: 60 requests for Qwen3-8B and Qwen3-1.7B, and the 30-request list used for answers up to 16,384 tokens. |

The run directories themselves (per-round ledgers, per-iteration timings, every answer) are too large for git
and are not in the repository. The column `run_dir` of `grid.csv` names them as they were on our disk,
under `results/P8_grid/`.

## Names

Run names read `<model>_b<batch>_c<answer limit>_r<repeat>_<setting>_k<draft length>`, for example
`8b_b8_c8192_r1_q4_sparse20_k7`. Settings: `base` (full model), `q4` (4-bit weights), `sparse20` (sparse
attention over 20% of the context), `q4_sparse20` (both). Names starting with `prof_` are the instrumented
runs.

To run the grid, follow [`docs/reproduce.md`](../../docs/reproduce.md).
