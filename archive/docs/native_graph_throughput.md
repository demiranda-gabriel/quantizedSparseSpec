# Native graph/async throughput candidate (prepared; GPU execution untested)

The pinned source exposes graph replay and async scheduling without an SM90 guard in those paths.
D1 passed the persistent attention, rematerialization and TopK kernels on A100, but graph/async runtime
compatibility has not been tested. The README says authors tested H100-SXM5 with CUDA12.9/PyTorch2.8;
our A100-SXM4-40GB build is CUDA12.8/PyTorch2.9. Source compatibility is a candidate, not a runtime PASS.

`serve/model/graph_model.py` uses torch.cuda.CUDAGraph/graph/replay with two phases of graph/metadata
buffers; `serve/scheduler/scheduler.py` and `spec_scheduler.py` use CUDA streams/events, a STALL state
and delayed verification for async CPU. `serve/run.py` exposes both flags and disallows graph+vanilla
attention at CLI. No H100-only scheduler/capture branch was found. The same native custom persistent
kernels remain enabled in eager mode; graph replay does not add a missing attention implementation.

Capture hardcodes token banks1,2,4,8,16,32,64,128,256,384,512,640 and captures each twice, ignoring nominal
maxbatch/numgraphs arguments. This can consume memory/setup at b8; captured coverage is recorded rather
than assumed. No source edits or bank reductions are included in the prepared benchmark.

The authors' `scripts/eval_specgen.sh` differs materially: batch128, offloading, minbudget192, mem.88 for
1.7B, Python-O/assertions disabled, fused temperature sampler (without project top20/.95), repeated
AIME24/LiveCodeBench/OlympiadBench workloads. Our candidate retains the exact D2 requested-size8 cohorts,
seeds/caps, oracle admission, min128, mem.85 and assertions, plus project sampling by default. Both use
TP1 at1.7B, BF16,k8,budget.05,greedy phase balancing andchunk256. It is a matched graph+async variant,
not a reproduction of every author benchmark setting.

CPU preparation only, from final_project:

```bash
code/envs/hf/.venv/bin/python code/scripts/benchmark_native_graph.py --dry-run
```

Prepared GPU command for a later explicit scheduling decision (not submitted by this preparation):

```bash
code/scripts/hqsub.sh D2_graph_async hf 3 -- code/scripts/benchmark_native_graph.py --out results/D/graph_async_throughput --max-seconds 2700
```

Ten immutable units = two8-input greedy pairs and three8-input sampled pairs, full/Pillar alternated;
original4/6-input tails excluded. `--unit greedy_full_00` allows a first small runtime/capture smoke with
the unchanged plan. No worker touches the old correctness worker, original native scripts, active phase
profile or D1 sources. Controller launches the SparseSpec environment directly, never uv sync.
Source hashes and atomic completed units support exact-command resume;45-minute controller budget,
process-group cleanup on timeout/turnover signal, and a five-minute launch window before a fresh child.
Remaining units may require another allocation; interrupted units restart. CPU tests cover cohort/seed,
configuration/target scope and matched total-token/total-time aggregation.

Default `--sampler warped` retains the approved .6/top20/.95 target for sampled arms and one-hot greedy.
Optional `--sampler native --out results/D/graph_async_native_sampler` uses upstream fused sampling and
changes sampled distribution to temperature-only. Never merge its timing/output population with warped
target results. `--execution eager --out results/D/eager_throughput_control` prepares a matching new
eager control if an isolated graph/async A/B is needed: this new throughput worker removes the old
per-round correctness observer, another difference from the historical eager measurements.

Workers use only boundary synchronization,32-token warmup, actual peak active count, native output IDs,
canonical capped token counts and measured graph coverage/banks. Setup/capture/warmup excluded from
engine_seconds; prefill, variable active tails, sampling and native scheduler overhead included. Native
output postprocessing removes its async dummy before our counts; its own printed token summary occurs
before that cleanup. Our result counts use returned IDs instead of that printed total. Raw outputs
remain available, with native EOS/cap limitations. No grades or new correctness gate are computed.

Output label: `production-config native throughput, correctness strict FAIL as before`. Original native
strict parity remains FAIL. Both toggles may alter numerical trajectories; a throughput improvement is
not a cache-correctness certificate, target-distribution equality or a combined-W4 engine result.

## Serialization-only correction after the first GPU unit

The original first full/BaseScheduler unit completed graph+async inference on A100, then failed
JSON output because graph padding counters inherited NumPy int64 from captured bucket sizes.
`graph_counters` now snapshots native Python integers before computing measured deltas. The engine,
sampler, cohort, seeds, graph banks and timer boundaries are unchanged. A CPU regression writes these
NumPy-derived counters through the actual atomic JSON writer;8 tests pass. No full result was committed
by the failed unit, and Pillar graph+async remains untested. Preserve the old log/FAILED artifact.

Source fingerprints intentionally change; resume the corrected experiment in a fresh directory:

```bash
code/scripts/hqsub.sh D2_graph_async_v2 hf 3 -- code/scripts/benchmark_native_graph.py --out results/D/graph_async_throughput_v2 --max-seconds 2700
```

Subsequent resumes use that exact corrected command. Old preflight plans for other variants also need
fresh output directories if used after this source update.

## Sampled-only workspace budget after v2 OOM

The v2 run persisted both greedy pairs and sampled_full_00, then sampled_pillar_00 failed during
warmup in the approved full-vocabulary top-p sort. It had39.26 GiB in use on a39.49 GiB GPU and needed
another304 MiB. The OOM report identifies477 MiB allocated in private graph pools; this does not support
attributing all usage to graph capture. Native KV allocation is about30.4 GiB at mem_fraction.85. The
legacy result field `graph_pool_memory_reserved_bytes` is actually total PyTorch reserved memory,
including KV/weights/workspaces; it is not graph-only memory.

`--mem-fraction .75` exposes the existing native allocation knob for both arms of a new comparison.
It reserves about3.95 GiB less for KV on this card, leaving more working space, while planned KV capacity
is about247k tokens versus at most132,193 oracle tokens for the original sampled8-input cohort. The
worker still checks actual capacity before running. Graph banks, warper, seeds, caps, admission,
scheduling and query chunk size are retained. This is an allocation variant, not an optimizer/sampler
change. It still needs a GPU test; memory arithmetic is not a runtime PASS.

Fresh six-unit sampled-only comparison and exact-command resume:

```bash
code/scripts/hqsub.sh D2_graph_sampled_m75 hf 3 -- code/scripts/benchmark_native_graph.py --suite sampled --mem-fraction .75 --out results/D/graph_async_sampled_m75 --max-seconds 2700
```

Keep v2's saved units/failure as separate evidence. Rerun BOTH sampled full/Pillar arms at.75; do not
pair an old.85 full result with a new.75 Pillar result. Memory fraction and source fingerprint are
frozen in the new plan. Old source plans cannot be resumed through the newly fingerprinted controller;
use their preserved artifacts for the earlier comparison.13 CPU tests pass for the serialization and
allocation variants; the new six-unit preflight passes. Assertions and oracle admission remain enabled.
