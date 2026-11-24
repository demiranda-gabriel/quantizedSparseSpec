# P2.9 v4 integration loader

The separate `w4_manifest_versions` adapter supports unversioned legacy1.7B proofs and explicitly
version4 proofs. Legacy semantics and tolerances remain unchanged. No existing producer, canonical
overlay source, or submitted v4 gate source was edited. New version-aware synthetic8B controller
and worker install the loader only inside their own processes, including the isolated serve module.

V4 requires matching versions/policies in plan, manifest, summary and every layer result; all model
layers completed; unchanged reference constants, seeds and both failed-case regressions; official
bitwise equality and changed-input graph replay; retained original BF16 failure diagnostics; original
probe/failure-log hashes and proof source hashes. It then applies the existing artifact SHA/header,
fusion order, quantization provenance, runtime ABI/SM80, exact repack, and required row checks.
The common numerical validator selects the primary seed because v4 has three cases per row/case;
the independent v4 validator still checks every seed and every regression. Reference keys keep their
approved v4 meaning. The original loader continues rejecting a v4 manifest.

The actual v4 bundle currently has7/36 completed layers and is deliberately rejected for integration.
Twelve CPU tests cover legacy compatibility, a complete version4 fixture with all seeds/regressions,
partial/mixed proofs, omitted cases, official/replay failure, new-reference tolerance failure, row
coverage and corrupt tensor bytes. Actual GPU integration waits for all36 layer gates to PASS.

Ready commands after full v4 completion (each controller resumes completed units):

```sh
code/scripts/hqsub.sh P2_align8b_v4_b8 hf 3 -- code/scripts/benchmark_aligned_w4_v4.py --model Qwen/Qwen3-8B --batch 8 --contexts 2048,4096 --k 4 --reserve-gib 5 --native-gate results/P2/native_scaling_small_8b_m70_p28/capacity_kernel_gate/result.json --manifest results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json --out results/P2/aligned_w4_8b_v4_b8 --max-seconds 2700
code/scripts/hqsub.sh P2_align8b_v4_b16 hf 3 -- code/scripts/benchmark_aligned_w4_v4.py --model Qwen/Qwen3-8B --batch 16 --contexts 2048 --k 4 --reserve-gib 5 --native-gate results/P2/native_scaling_small_8b_m70_p28/capacity_kernel_gate/result.json --manifest results/P2/marlin_gate_8b_fp32_v4/marlin_manifest.json --out results/P2/aligned_w4_8b_v4_b16 --max-seconds 2700
```

Use `--dry-run` before submission to validate the completed bundle and capacity plan without loading
weights. Default k4 preserves the8B GQA packed-query guard. These are matched synthetic greedy windows
for weight/attention speed diagnosis. Real-prompt sampling/accuracy and emitted-path probability
agreement remain separate gates, as does the earlier strict native greedy FAIL.
