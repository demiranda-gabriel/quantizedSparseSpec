# P2.5 Marlin ABI, repack and projection gate

CPU preparation only until an allocated GPU run completes. No native engine or environment is
modified. The implementation is **vLLM0.12 Marlin installed in the SparseSpec environment**, not a
vendored kernel. Its _C.abi3.so is currently the same hard-linked binary as the vLLM environment's
copy; package/source/binary SHA256 and the actually loaded module path are recorded/checked.
Use direct SparseSpec Python in workers; never uv-sync away custom FlashInfer.

From final_project, Claude can run one layer first:

```sh
code/scripts/hqsub.sh P2_marlin_l0 hf 3 -- code/scripts/check_marlin_draft.py --layers 0 --out results/P2/marlin_gate_l0 --max-seconds 2700
```

Then use a separate output directory for the full28-layer artifact/gate:

```sh
code/scripts/hqsub.sh P2_marlin_all hf 3 -- code/scripts/check_marlin_draft.py --out results/P2/marlin_gate --max-seconds 2700
```

Repeat an identical command to resume completed layers. One controller locks its output. Each layer
is a fresh allocated-GPU child; timeout/turnover kills the child process group and resumes from its
unfinished layer. No new layer starts with less than five minutes left; legs are2700seconds. An ABI,
reference or numerical failure stops with FAILED.json and worker.log. Do not relax tolerances after
seeing results. A slower W4 GEMM is a valid timing observation, not a correctness failure.

CPU --dry-run reads safetensors headers and hashes source bytes in bounded streaming buffers; it
does not construct a model or load weight tensors. File fingerprints are cached by size/mtime for
resume. GPU workers recheck file stamps and frozen gate-source hashes and read only one layer's
weights with safe_open. Source artifacts remain untouched. Repacked per-layer safetensors and their
digests are written under the output layer directories; marlin_manifest.json records partial/full
coverage. A one-layer PASS has full_model_artifact=false and cannot authorize a full model adapter.
The original config_qspec.json says model_revision=unknown; the gate preserves that provenance.

The approved artifact is compressed-tensors int32[N,K/8] with biased codes: signed[-8,7] plus8 in
little-endian nibbles, and BF16 scales[N,K/128]. No g_idx, zero points, activation quantization or KV
quantization is accepted. Q/K/V are concatenated in that logical output order before transpose/
Marlin repack, as are gate/up. o_proj/down_proj remain separate. Header checks cover all196 original
projection matrices; native fused shapes are4096×2048,2048×2048,12288×2048,2048×6144.

The GPU gate uses uint4b8, BF16 activations/output/scales, group128, full K, empty group/order/zero
tensors, FP32 reduction and no atomic-add reduction. A persistent caller-provided output must be
honored. Independent CPU inverses check exact signed-code and scale reconstruction after repacking.
The codes/scales must reconstruct the existing dense_bf16 **quantized** weights exactly; that artifact
is the numerical reference, not the original unquantized BF16 target.

The same fused CT tensors also pass through the installed MarlinLinearKernel parameter-layout and
process_weights_after_loading path. Its packed weights/scales must exactly equal the low-level path.
A temporary rank0/world1 parameter-construction shim avoids initializing a full distributed vLLM
engine; the official transformations and kernel remain unchanged. This is a TP1 layer comparison,
not proof of a full vLLM/native model equivalence.

Before any GPU run, fixed numerical criteria are:

| Comparison | Relative L2 limit | Elementwise relative term | RMS absolute term |
|---|---:|---:|---:|
| Raw Marlin vs reconstructed dense BF16 GEMM | .010 | .020 | .020 |
| Raw Marlin vs official MarlinLinearKernel | .003 | .005 | .005 |

Both the L2 limit and every element's `abs(error) <= rtol*abs(reference) + atol_rms*RMS(reference)`
must pass, with finite values. RMS is clamped only at1e-12 for a zero reference. These criteria are
checked for every requested layer/projection at M8/64/128/256/640, first on seeded BF16 random inputs
and then on changed inputs after graph capture. Any layout/weight-code/scale mismatch is exact FAIL.
Passing linear gates does not waive native emitted-path/cache correctness requirements.

For each M, the microbench records20samples with20calls per warm sample, alternating W4/BF16 arm
order. Eager-warm events include launch gaps. Graph-warm captures20calls and amortizes replay cost.
Graph-L2-pressure captures one call and touches128MiB before its event window, outside measured
GEMM time. That is a cache-pressure proxy, not a proof of universally cold HBM. Repeated small
projections can fit L2 and exaggerate a full model's W4 saving; report all three modes.

BF16 uses the same reconstructed W4 matrix in torch.mm with BF16 inputs/output and a persistent
output. Its geometry matches the target projection; this isolates kernel format, not quantization
accuracy. The Torch BF16 reduction flag is recorded. A four-projection sequence in native order is
also timed using independent fixed inputs. It omits attention, norms, activations, LM head, cache,
verification, STALL and scheduler costs, and is not a measured transformer-block or decode step.
No sum of isolated medians is presented as model latency or end-to-end speedup. Percentiles describe
timing samples, not independent-run confidence intervals.

The frozen manifest and kernel flags are the proposed input contract for P2.6. Engine integration
is still an unapplied design scaffold in docs/P2_aligned_w4_integration.md; no W4 view is active.
