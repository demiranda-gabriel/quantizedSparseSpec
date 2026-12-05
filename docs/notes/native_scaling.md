# P2.2 native graph/async scaling

First GPU audit: the512k reference gate and full baseline pass, but mem_fraction.85 exhausts
memory during Pillar graph capture. Use the corrected.70 commands below with fresh output paths.
The existing runner supports this configuration directly; no fingerprinted producer or upstream
code change is required. P2.1 evidence is in
`coord/reviews/P2_hypothesis_codex.md`. This benchmark measures the native engine's synthetic
scaling surface, not quality, exactness or combined W4 execution. Prior native strict FAIL remains.

From final_project, Claude can submit the whole resumable grid:

```sh
code/scripts/hqsub.sh P2_scaling_grid_m70 hf 3 -- code/scripts/benchmark_native_scaling.py --mem-fraction .70 --out results/P2/native_scaling_512k_m70 --max-seconds 2700
```

Repeat that identical command to resume. At most one controller may own an output directory.
The first leg runs a kernel reference gate before any model units. Default grid: batches8/16/32/64,
prompt lengths2048/4096/8192/16384, k8; k4/8/12 at b8/L8192; aligned and phase-staggered Pillar
scheduling plus one full baseline per cell. There are53 units including the gate. Each model unit
is a fresh process. No new unit starts with less than five minutes left;2700s legs terminate child
process groups on timeout/turnover and resume only unfinished units. A killed unit restarts, not
its completed siblings. Frozen source/config mismatches require a fresh output directory.

A small first GPU check, with an independent output directory, is:

```sh
code/scripts/hqsub.sh P2_scaling_small_m70 hf 3 -- code/scripts/benchmark_native_scaling.py --batches 8 --contexts 2048 --k-sweep-cell '' --mem-fraction .70 --out results/P2/native_scaling_small_m70 --max-seconds 2700
```

Then inspect the reference gate and full/naive/greedy results before launching the full grid. For
a stock-capacity control use a fresh output directory and `--index-capacity stock` with that small
grid; keep the new variant's result separate. Supply still determines launch timing; Codex does
not submit jobs or build/load models on a login node. Do not uv-sync the custom SparseSpec env.

The two capacity constants are changed before initialization to512k/512k, equivalent to the stored
diff in third_party_patches. No upstream files are edited. Three draft and three score buffers
(scratch plus two metadata phases) increase by about1.3125GiB at the1.7B shape. The kernel reference
gate checks actual k+1 query strides against the upstream BF16 reference and exact TopK near the
score-buffer tail. Every model unit also validates estimated/actual pool capacity, configured
index bounds and loaded source identities before running.

The initial.85 run allocated a30.40GiB pool on the observed39.4935GiB A100. Pillar additionally
retains1.96875GiB of512k draft/score buffers (three copies each), request state and workspaces.
Both arms capture the fixed12-bank policy twice, through640 rows, even at b8; the log shows about
1.760GiB capture growth. Both Pillar units failed at the second640-row graph's eager BF16 head,
requesting186MiB with157.25MiB free. Decode timing never began; this is not a measured slow cell.

At.70 both arms calculate the same229179-page pool instead of284641 pages, freeing5.924GiB on
that device. The pool remains fully resident and allocator cache settings are unchanged. Do not
compare an.85 full baseline with a.70 Pillar result: rerun both under the same configuration.
The smaller pool means some long/big cells are explicit capacity skips, not timing observations.
On that GPU the conservative grid admission bound fits b8 through16k,b16 through8k,b32 through4k,
and b64 at2k. Actual allocation and captured-bank/runtime guards still decide each unit.

All requests are admitted using the unchanged oracle capacity checks, repeated before the first
forward. Prompts are seeded random token IDs of equal length and differ by request. Per-request
prefill chunks keep total prefill queries at or below256, avoiding a b64×256-row logits spike.
EOS and ordinary retirement are disabled, with an independent finite context/progress guard.
After every request is prefilled and the fastest request reaches32 logical output slots, the
window begins. It ends when the fastest request adds256 more slots. Slower requests can add fewer;
their exact endpoint deltas and total output rate are saved. Prompt length is fixed; actual KV
contexts grow within the short window and their range is reported. Timing excludes all prefill,
capture and warmup. Neither arm may lose an active request during the window.

Bulk admission makes all NORMAL requests receive the same initial phase even under the native
greedy policy. The synthetic greedy variant therefore assigns round-robin initial_idx values
before prefill; native steady transitions are preserved. The naive variant keeps aligned startup.
These are controlled phase layouts, not a reproduction of the authors' lazy admission trace.
Greedy layouts can contain mixed DRAFT/VERIFY/STALL requests; do not assign a mixed forward's cost
to a single request phase. Naive runs expose pure phases and their STALL-only loops.

Both arms use graph+async, BF16 target/cache, project greedy warping, budget.05/min128, assertions
enabled, no offloading, and the same prompt seeds. Greedy sampling avoids the sampled full-vocab
sort bottleneck and matches C2's temperature0 comparator; conclusions about the earlier sampled
throughput need a separately labeled workload. Synthetic acceptance is not reasoning acceptance.
Logical output counts exclude provisional draft suffixes and include the async pending slot;
the token may still be a host placeholder for an already-produced GPU token. No text is graded.

The only explicit device synchronizations added by this measurement are at window boundaries.
Two CUDA events per model forward are recorded on the current forward stream and resolved after
the final synchronization. Existing scheduler-internal synchronization is retained. Event timing
is model/graph execution including its enqueued buffer operations; it is nested inside whole-loop
wall timing and must not be added again. Host loop spans can include waits on earlier work, so
they are not independent GPU phase times. The total engine time divided by **all** scheduler loops
includes STALL-only loops; the forward-call denominator is also reported separately.

Each result includes request-phase fractions, pure/mixed loop fractions, accepted/proposed counts,
mean E[R], actual/padded graph rows, capture coverage, KV context ranges and raw iteration records.
Capture banks are unchanged: k8 pure verification sizes72/144/288/576 replay128/256/384/640 under
the native padding tolerance. Report the extra GEMM/head rows, not just capture percentage.
Round counts can straddle window boundaries, so round-pooled E[R] need not exactly equal total
window tokens divided by round count. Use raw rows/endpoints to assess coverage.

Pool/index-infeasible cells and runtime CUDA OOMs retain explicit skip records; other failures stop
the controller. An OOM in the kernel reference gate always stops. DONE means every planned unit
was measured or explicitly skipped, not every cell fit. At.85 the b16/L16k,b32/L8k,b64/L4k diagonal
fits the nominal pool but extra buffers may still force runtime OOM. A lower `--mem-fraction` needs
a fresh output and can exclude those cells by pool capacity. No physical fit is promised by preflight.

The report includes exact matching **existing** C2 BF16 target/decode values, leaving missing cells
blank. C2 uses prefix-cached paired subtraction with different prompts and a different protocol.
To fill the requested grid separately (resumable per committed C2 cell), Claude may run:

```sh
code/scripts/hqsub.sh P2_vllm_bf16 vllm 3 -- code/scripts/bench_vllm.py --model Qwen/Qwen3-1.7B --quant bf16 --batches 8,16,32,64 --contexts 2048,4096,8192,16384 --decode-n 256 --repeats 20 --out results/P2/vllm_bf16
```

That existing C2 script also measures its labeled prefill-API column and is not hard-timeboxed like
the native controller; prefer one batch/context per invocation with distinct output directories if
allocation legs are short. It is an optional comparator job, not automatically submitted. The
initial native report reads only the reviewed existing C2 directory; new comparator results should
be audited before joining, rather than silently interpolated or substituted.
