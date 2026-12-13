# Live demo

![Recording of the live demo](demo.gif)

*A 33-second recording; full resolution in [`demo.mp4`](demo.mp4).*

Two engines answer the same prompt side by side in a terminal: the unmodified Qwen3-8B on one GPU, and the
4-bit + sparse self-speculative version (draft length 7) on another. Both use the engine, proofs and settings
of the poster's headline run; only the prompts differ. You can chat with the model or run benchmark math
problems, and the view shows the tokens per second of each side and the speedup.

```
+--- Full model (16-bit, plain decoding) ---+--- 4-bit + sparse self-speculation ---+
| 533 tok/s | 28903 tokens in 54.2 s | done  | 723 tok/s | 30539 tokens in 42.2 s    |
| answer 15x - 80 is CORRECT                 | answer 15x - 80 is CORRECT            |
| ...the text of request 1, as generated...  | ...                                   |
+--------------------------------------------+---------------------------------------+
  Speedup: 1.36x
```

## Run it on your machine

You need **two NVIDIA A100 GPUs with 40 GB** (one per engine; they can be on one node) and a terminal on a
machine that sees the same project directory. The steps below start from nothing. Steps 1 and 2 are the
repository's ordinary reproduction path and are also the check that the engine works on your hardware.

**1. Set up the project.** Follow [`docs/setup.md`](../docs/setup.md) (directory layout, Python
environments, engine sources, models) and section 1 of [`docs/reproduce.md`](../docs/reproduce.md) (build the
engine, make the 4-bit weights, run the GPU kernel checks). All commands below are run from the project
directory that contains `code/`.

**2. Run the two headline runs and check the engine.** On one A100, about 20 minutes each:

```sh
bash code/experiments/poster/run_all.sh 8b_b8_c8192_r1_base 8b_b8_c8192_r1_q4_sparse20_k7
uv run --project code/envs/hf python code/experiments/poster/build_table.py
```

The first command must end with `[grid] 2 jobs, 0 failed`; the draft's run is followed by its validation.
In `results/poster_grid/grid.csv`, column `ratio_all` of the draft's row should be close to 1.45 (we measured
1.4545 and 1.457 on an A100). If it is, the engine works and is as fast as ours. The demo needs these two
finished runs: it reuses their settings (`plan.json`) and their compiled GPU kernels, so nothing is rebuilt.

**3. Start the two engines.** Inside a job or shell that has the two GPUs:

```sh
bash code/demo/start.sh                    # uses GPUs 0 and 1; DEMO_GPUS=2,3 bash code/demo/start.sh for others
```

It starts both engines in the background and waits until both report `ready`, two to five minutes. If one
exits, the script says so; the reason is in `results/demo/session/<side>/worker.log`.

**4. Check the demo.** Without opening the view:

```sh
code/envs/hf/.venv/bin/python code/demo/tui.py --check
```

This runs the default math turn on both engines, prints the final lines of both answers and ends with
`CHECK PASSED`. On two A100s we measured 533 and 723 tokens per second (1.36 times), 8 of 8 problems solved
on each side, in under a minute.

**5. Open the demo.** In any terminal that sees the project directory (it uses no GPU, so a login node is
fine); make the window wide:

```sh
code/envs/hf/.venv/bin/python code/demo/tui.py
```

**6. Stop the engines** with `/stop` in the view, or `code/envs/hf/.venv/bin/python code/demo/tui.py --stop`.
They hold both GPUs until then.

On a cluster with HyperQueue, `DEMO_HQ=hq bash code/demo/start.sh` submits the two engines as two one-GPU
jobs instead of running them in the current shell (this is how the authors run it).

## Disclaimer: other GPUs

**Everything here was built for, and only tested on, the NVIDIA A100 with 40 GB.** On any other GPU (an H100
or H200, an A100 with 80 GB, an RTX card) the demo does not run as it is: the code refuses to start, and
nothing built on an A100 can be reused except the 4-bit weights. Use A100s with 40 GB if you can get them.
Porting is possible in principle, but nobody has done it; expect code changes, not a rerun of commands.

Two things to know before starting a port:

- **The speedup will be a different number.** The poster's 1.46 times is specific to the A100. It depends on how
  a step's time splits between reading weights and reading the cached context, which changes with the GPU's
  memory speed and with how many requests fit. A port measures a new result; it does not reproduce ours.
- **What carries over:** the 4-bit weights in `models/` (the GPTQ quantization does not depend on the GPU),
  the Python environments, the model download and the workload files.

### Porting checklist (for you or your coding agent)

These are pointers from reading the code, in the order to work through them. None of it was tried. Line
numbers are those of this commit.

1. **Allow the new GPU generation in the build.** `qspec/sparsespec_build.py:48` sets
   `TORCH_CUDA_ARCH_LIST="8.0"` (the A100's compute capability; H100 and H200 are 9.0). Change it, then
   rebuild the engine as in `docs/setup.md`, section "Upstream engine sources". `tests/test_sparsespec_build.py`
   asserts the old value.
2. **Relax the hardware checks.** These refuse any GPU whose compute capability is not (8, 0), and one also
   requires "A100" in the device name: `qspec/sparsespec_check.py:102`, `qspec/w4_draft.py:116` and `:166`,
   `scripts/real_8b_worker.py:37`, `scripts/benchmark_native_scaling_worker.py:70`,
   `scripts/marlin_gate_worker_v4.py:45`, `scripts/sparsespec_check_worker.py:35`,
   `scripts/sparsespec_kernel_smoke.py:31` and `:59`. Find the rest with
   `git grep -n -i "capability\|a100\|sm80"`. Replace each with the capability of the new GPU; do not delete
   them, because the proof files record the capability they were made on and later steps compare against it.
3. **Check that the 4-bit kernel exists for the new GPU.** The draft uses the Marlin kernel shipped with
   vLLM 0.12.0 (`qspec/w4_draft.py` checks the version). Confirm that this build supports the new compute
   capability before going further; if it does not, the port stops here.
4. **Redo every proof on the new GPU.** Run section 1 of `docs/reproduce.md` from "Proof that the 4-bit
   kernel computes what the weights say" onwards (skip quantizing, keep `densify.py`). The proofs must pass
   on the new hardware as they are; a failing proof means a kernel computes something different there, and
   lowering its threshold would void the "lossless" claim.
5. **Expect every plan and proof to be invalidated by steps 1 and 2, and regenerate them.** Plans and proofs
   store hashes of the source files they were made with (`source_hashes`), and runs refuse to start when a
   file has changed. This is intended. Delete `results/poster_grid/` and re-plan
   (`experiments/poster/plan.py`) after the code changes, never edit a hash by hand.
6. **Rerun the two headline runs** (step 2 above) and their validation. The engine sizes its context pool
   from the GPU's total memory (`--mem-fraction .85 --reserve-gib 5` in `experiments/poster/plan.py:64`), so
   a larger GPU holds more cached tokens without a change. Record the new speedup; it replaces 1.45 as the
   reference for your machine.
7. **Adjust the demo's length limit.** `PAGE_LIMIT = 8300` in `demo/worker.py` is the number of prompt plus
   answer tokens per request that 8 requests fit on 40 GB. On a GPU with more memory it can be raised in
   proportion to the pool the worker reports (`kv_pages` in `<session>/<side>/status.json`: 72,654 on our
   A100); the engine's compiled graphs allow at most 16,384 answer tokens. On a GPU with less than 40 GB the
   headline setting does not fit and both the limit and the planned runs must shrink.
8. **A larger batch needs more work.** The demo requires a plan with a batch of 8 (`BATCH = 8` in
   `demo/worker.py`, checked against the plan). Using the extra memory of a large GPU for more requests at
   once, where sparse attention gains more, needs new plans, new 4-bit proofs for that batch size
   (`--rows` in step 4) and a new pair of runs for the demo to load.
9. **Run the tests and the demo check.** `uv run --project code/envs/hf pytest code/tests` after updating the
   assertions touched above, then `tui.py --check` (step 4 of "Run it on your machine").

## Commands in the view

| Command | What it does |
|---|---|
| any text | Chat: the model answers your message; the conversation continues over turns. |
| `/math` | The 8 benchmark problems that every measured run solved (see below). Shows the first. |
| `/math easy 3` | The same 8, showing the third (1 to 8; higher numbers have longer answers). |
| `/math N` | Benchmark problem N (0 to 59) and the 7 after it, whatever the outcome. `/math random` picks N. |
| `/cap N`, `/cap max` | Maximum answer length in tokens. Default `max`: about 8,000, what 8 requests fit on one 40 GB GPU. |
| `/think on`, `/think off` | Let the model reason before it answers (chat only; default on). |
| `/reset` | Forget the conversation. |
| `/quit` | Leave the view; the engines keep running and the view can be reopened. |
| `/stop` | Shut both engines down. |

## What is shown, precisely

- **Each turn is a batch of 8 requests**, the batch size of the headline result. The panes show request 1; the
  speed is the total over the 8. In chat the 8 requests are 8 samples of the same prompt. In `/math` they are
  8 problems, and a turn lasts until all 8 have finished.
- **The two sides give different text.** Both sample from the full model's probabilities, with different random
  numbers; see [`docs/correctness.md`](../docs/correctness.md). For the same reason the number of problems
  solved can differ between the sides; 8 problems are far too few to compare accuracy (poster panel 6 does).
- **The speedup depends on the answer length.** Measured on 2026-12-06 and 2026-12-07 on A100 GPUs:

  | Turn | Speedup | Duration |
  |---|---|---|
  | Chat without reasoning, about 100 tokens | none (0.99 times) | 2 s |
  | Chat with reasoning, about 400 tokens | 1.2 to 1.3 times | 5 s |
  | `/math` (answers of 1,500 to 5,500 tokens) | 1.36 times | under 1 min |
  | `/math 0` at the full limit (answers up to 8,000 tokens) | 1.44 times | 2.5 min |

  The poster's 1.46 times is for answers up to 8,192 tokens. Sparse attention saves more as the cached context
  grows, so short answers show mostly the gain of the 4-bit weights.
- **The problems of plain `/math` were chosen for reliability, not at random.** Of the 30 distinct problems in
  the poster's workload, they are the 8 with the shortest answers among the 10 that all 82 measured runs of
  Qwen3-8B with answer limits of 8,192 or 16,384 tokens solved (every draft type and the full model). Many of
  the other problems are too hard for this model within 8,000 tokens; `/math N` shows those as they are.

## How it works

`launch.py` builds the engine's environment exactly as the benchmark does and starts `worker.py`, which loads
the engine once and then answers requests in a loop. `tui.py` is the terminal view. The parts talk through
files in the session directory (default `results/demo/session`): the view writes `requests/NNNN.json`, each
engine appends the tokens of request 1 to `<side>/turn_<id>.jsonl` and keeps its state in `<side>/status.json`.
This is why the view can run on a different machine from the GPUs. `worker.py` refuses to start if the
engine sources differ from the ones the two headline runs were made with.

The two finished runs are looked for in `$QSPEC_DEMO_GRID`, then `$QSPEC_GRID`, then `results/poster_grid`.

## Limits

- One 40 GB A100 per engine; the engines' settings (memory pool, compiled kernels) are those of the headline
  run and were not tried on other GPUs.
- A batch of 8 only. A single request at a time would need a new engine configuration and was not measured.
- Tested on the authors' cluster (2026-12-07); steps 1 and 2 were not replayed from an empty machine (see
  `docs/setup.md`, "How far this guide was tested").
