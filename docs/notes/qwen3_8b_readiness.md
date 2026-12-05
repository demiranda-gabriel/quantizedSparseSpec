# P2.8 Qwen3-8B native readiness

The pinned model architecture and loader support the cached 8B shapes without changing the shared
SparseSpec checkout. This is source/header compatibility, pending native GPU reference and integration
gates. The default k8 has a separate score-tile problem described below; start with k4.

CPU header audit of revision b968826d9c46dd6066d109eabc6255188de91218 passes all399 tensors across5 shards:
36 layers, hidden4096, intermediate12288,32 query/8 KV heads,head_dim128, vocab151936, untied head.
All native state names/shapes/BF16 dtypes match, including per-head q_norm/k_norm. No tensor values,
large model, CUDA or compilation were loaded on the login node. Native ModelArgs reads HF config;
Transformer.from_pretrained handles indexed shards, assigns CPU weights, transfers to GPU and fuses
Q/K/V and gate/up in the same order as the W4 gate. Runtime loader/output parity is still untested.

The four fused projection shapes (N,K) are wqkv=(6144,4096),o_proj=(4096,4096),w12=(24576,4096),
down_proj=(4096,12288). They meet the existing Marlin N%64/K%128 and group128 requirements.

The native rematerializer chooses tile32 for packed_Q<=48, otherwise64, and emits reduced scores
only for qo_idx==0. At8B GQA4,k8+bonus gives36 packed Q rows, larger than its selected32 tile.
The planner now fails closed on this known undersized range. k4 gives20/tile32; k12 gives52/tile64.
Both still require the existing native attention/score/top-k GPU reference gate. An 8B k8 run needs
a separately reviewed tile fix and a fresh source-specific gate. No upstream patch is applied here.

## Memory admission estimate

GPU follow-up: the first1.7B native512k run OOMed at.85 while capturing its fixed graph banks.
The native-only .85 table below is an earlier CPU admission estimate, not validated graph-fit
evidence. Use --mem-fraction .70 for new native runs, including the command below; the observed
failure shows that the native wrapper/graph reserve estimate needs GPU validation. Aligned runs
have their separate explicit target+packed+reserve charge and must pass their own capture gates.

The following uses exactly40,000,000,000 physical bytes,mem_fraction=.85,k4,warm32,decode256,
and512k draft/verify index extents. A100 marketing capacity must not be substituted for the device's
actual total_memory; runtime pool/index checks remain authoritative. These are analytic planning
fits, not observed CUDA/graph allocations or a guarantee against OOM.

- Actual BF16 target:16,381,470,720 bytes (15.256GiB); untied embedding/head already included.
- Extra W4 block linears plus BF16 scales:3,581,411,328 bytes (3.335GiB). Target BF16 weights stay resident.
  Draft containers share embedding/head/norms; no second BF16 block copy is retained.
- Shared BF16 KV:147,456 bytes/token (144KiB); sparsity does not shrink target-history storage.
- Three copies of512k int32 draft indices plus FP16 verify scores:2.531GiB, independent of batch.
- Request probabilities/selection:.098/.196/.392GiB at b8/16/32; sampler/logit estimate at k4:.362GiB.
- The P2.7 reserve minimum, including wrapper/graph/headroom allowance, is4.491/4.590/4.786GiB.
  Four GiB is insufficient for8B. The model-aware aligned default is5GiB, charged in every arm.
- Native QKV/gate-up loading fusion can transiently add up to.375GiB for cat+destination tensors;
  this occurs before pool allocation. Full 8B weights remain CPU-only until the GPU worker loads them.

Native BF16 allocates its entire pool using the upstream nominal16GB model subtraction, giving122070
pages here; actual target exceeds that nominal value by381470720 bytes. The remaining physical
headroom covers the conservative reserve estimate at these batches. The matched aligned runner charges
target+packed+5GiB identically in all3 arms, leaving58786 KV pages. Controls consequently admit fewer
tokens than the older native-only runs; do not compare those unmatched controls as a W4 speedup.

| b | L | Required pages including growth | Native BF16 planning fit | Matched aligned three-arm fit |
|---|---|---|---|---|
|8|2048|18944|yes|yes|
|8|4096|35328|yes|yes|
|8|8192|68096|yes|no|
|8|16384|133632|no|no|
|16|2048|37888|yes|yes|
|16|4096|70656|yes|no|
|16|8192|136192|no|no|
|16|16384|267264|no|no|
|32|2048|75776|yes|no|
|32|4096|141312|no|no|
|32|8192|272384|no|no|
|32|16384|534528|no (also index)|no (also index)|

At a hypothetical exact40GiB, the matched aligned pool admits b8,L8192 and b16,L4096 too;
b32,L2048 is at the boundary and should not be selected before checking actual reported memory.
Generate the exact byte arithmetic for another physical size with --gpu-bytes; do not infer an
actual allocation result from the analytic table. Selected sparse budgets at these contexts remain
below the native6144-per-request limit.

```sh
code/envs/hf/.venv/bin/python code/scripts/native_model_readiness.py --model Qwen/Qwen3-8B --k 4 --out /tmp/qwen3_8b_readiness.json
```

## Model-specific entry points and commands

All three planners accept --model Qwen/Qwen3-8B. Omitted outputs/checkpoint/proofs resolve to8B-specific
paths; 1.7B defaults retain their previous locations. Explicit paths are still validated and plan/source
drift rejects resume. Native/aligned 8B defaults select k4 (1.7B retains k8); the 8B default k sweep is
disabled to avoid silently including the rejected k8 variant. Marlin now handles both single-file and indexed sharded packed/reconstructed
checkpoints; completed dense_bf16/ is required. quantize.py's dense/ still contains integer tensors despite
save_compressed=False and is never a fallback. Run densify.py, which writes true BF16 weights, a validation
report and DONE. The gate checks those completion/config/report records and fingerprints them. Every shard
and index is fingerprinted, every requested tensor is header-validated, and GPU tensor reads are lazy.
Checkpoint model identity/geometry/revision must agree with the selected pinned target; original
quantizer revision unknown remains explicitly unknown. Repack/numerical/changed-input gates are unchanged.

Fresh directories are mandatory after these planner/Marlin-worker source changes. Do not reuse an older
dry-run plan. The frozen native scaling worker and shared upstream sources are unchanged. Claude owns all
submissions; run only when slots are available, at most3 jobs in flight, at most3 CPUs per GPU task.
From final_project, first generate the native proof and paired BF16 controls:

```sh
code/scripts/hqsub.sh P2_native8b_k4_m70 hf 3 -- code/scripts/benchmark_native_scaling.py --model Qwen/Qwen3-8B --batches 8 --contexts 4096 --k 4 --k-sweep-cell '' --schedulers naive --index-capacity 512k --mem-fraction .70 --out results/P2/native_scaling_small_8b_m70_p28 --max-seconds 2700
```

After quantization, finish the true BF16 reconstruction before any Marlin gate:

```sh
code/scripts/hqsub.sh P2_densify8b quant 3 -- code/scripts/densify.py --model Qwen/Qwen3-8B --setting gptq-w4g128
```

Then first test one layer; this alone does not authorize integration:

```sh
code/scripts/hqsub.sh P2_marlin8b_l0 hf 3 -- code/scripts/check_marlin_draft.py --model Qwen/Qwen3-8B --layers 0 --rows 8,16,32,64,128,256,640 --out results/P2/marlin_gate_8b_l0_dense_v2 --max-seconds 2700
```

Then all36 layers in a separate resumable output directory:

```sh
code/scripts/hqsub.sh P2_marlin8b_all hf 3 -- code/scripts/check_marlin_draft.py --model Qwen/Qwen3-8B --layers all --rows 8,16,32,64,128,256,640 --out results/P2/marlin_gate_8b_all_dense_v2 --max-seconds 2700
```

Only after full-model Marlin PASS and the matching native stride5 kernel PASS:

```sh
code/scripts/hqsub.sh P2_aligned8b_k4 hf 3 -- code/scripts/benchmark_aligned_w4.py --model Qwen/Qwen3-8B --manifest results/P2/marlin_gate_8b_all_dense_v2/marlin_manifest.json --native-gate results/P2/native_scaling_small_8b_m70_p28/capacity_kernel_gate/result.json --batch 8 --contexts 4096 --k 4 --reserve-gib 5 --out results/P2/aligned_w4_8b_dense_v2 --max-seconds 2700
```

The three-arm role/replay/poisoned-suffix gates, matched graph banks, target byte checks and raw ledgers
remain mandatory. Report k+2=6 request-cycle denominator including STALL. The W4-to-q rejection-path
provenance check called out by the P2.7 reviewer remains a GPU integration audit item. Native strict
greedy correctness FAIL is unchanged; these commands do not establish model exactness.

## Expected effect from existing data only

The 1.7B vLLM BF16 decode fits give context slopes .0866us/token at b1 and .6872us/token at b8,
with intercepts about5.12/5.23ms (results/C/vllm_bf16_v2/timing.jsonl). That supports looking for sparse
savings at larger b and L, but is not a native sparse-kernel measurement. Relative to1.7B,8B has
4.93x the quantizable block parameters,2x the BF16 head width and only1.286x the BF16 KV bytes/token;
W4 therefore has more block-weight traffic to remove, while the context/batch at which sparse KV
reads dominate may move higher. Larger attention query compute, graph behavior, L2 residency and
native overhead still need measurement; no latency or acceptance is extrapolated. Measure b8,L4096,k4
first: it fits the conservative matched three-arm budget, exercises meaningful KV traffic and avoids
the known k8 tile issue. Extend to8k only after actual memory and the first local integration gates pass.
