# Proposed v4 Marlin numerical reference policy — review required

Status: proposal only. Neither v2 nor v3 is relabelled PASS. No gate, tolerance or native inference
precision setting is changed by this document. No v4 implementation or rerun before Claude reviews it.

The layer1/down_proj/M256 probe exactly reproduces the old failure. Raw Marlin equals official Marlin
and eager equals graph bit for bit. At the worst old-gate element[130,1838], raw=-.0625, default BF16
GEMM=-.11474609375, FP32=-.06252002716. Default BF16 itself violates the old envelope against FP32;
turning off reduced BF16 accumulation removes the violation. Raw versus FP32 rounded to BF16 has
relativeL2 .00008598 and max-scaled error .263001, within the frozen limits. This establishes a reference
accumulation artifact for this input, not a packing or graph defect. Layer16/M32 needs its own probe.

The .25 global max-absolute error does not locate the worst scaled element. One normal BF16 output ULP
is at most .78125% of magnitude, already below the old2% relative allowance even before its RMS floor.
The failing near-zero/cancelled output differs by many output ULPs. An arbitrary new one/two-ULP cutoff
is therefore not a justified repair; near-zero ULP counts can also be dominated by FP32 reduction order.

## Authoritative arithmetic

1. Preserve the literal reconstructed weights `W_bf16 = BF16(signed_int4_codes * saved_group_scales)`.
   Require exact equality with dense_bf16, unchanged independent code/scale round trips and official repack
   checks. Do not use unrounded FP32 code*scale weights as the reference matrix: the probe demonstrates
   that this is a different matrix and does not explain the original failure correctly.
2. For each fixed BF16 activation X, compute `R_fp32 = X.float() @ W_bf16.float().T`, with TF32 disabled
   and full FP32 matmul precision explicitly recorded. Keep R in FP32 for numerical acceptance; do not
   silently round it before the authoritative comparison. This is an arithmetic reference, not a model
   distribution or emitted-path certificate. The probe's rounded-reference result does not itself pass
   this proposed direct FP32 test; v4 must execute it.
3. Compare both raw Marlin BF16 output and a strict BF16 GEMM (reduced-precision reduction disabled)
   directly against that same R_fp32. Restore native/default precision flags outside reference computation.
   Keep default BF16 GEMM with reduced accumulation enabled as a separately labelled diagnostic and
   timing comparator, rather than treating its low-precision partial sums as numerical ground truth.

## Acceptance and diagnostics

Keep the numerical constants unchanged: relativeL2<=.01 and every element
`abs(output-R_fp32) <= .02*abs(R_fp32) + .02*RMS(R_fp32)`, for raw Marlin and strict BF16 reference.
Keep raw-versus-official limits unchanged (.003 relativeL2 and .005 relative+.005RMS), all exact repack
checks, finite checks, persistent output pointer check and changed-input graph/eager check. Record bitwise
official/eager equality as well. No new threshold is selected to admit the two failed elements.

Report BF16 ULP-normalized errors relative to rounded R_fp32, reference magnitude/RMS, worst index/value,
and quantiles; these are diagnostics, with no post-hoc ULP cutoff. Retain old default-BF16 comparison metrics
and their failures in the v4 output so the policy change remains reviewable. If the unchanged envelope
fails against full FP32, v4 FAILS; investigate rather than increasing constants or dropping the case.

Keep BF16 timing under its original native/default arithmetic, clearly named; a strict-reference timing
must not replace it without a separate label. Native targets/controls, W4 kernel options, activations and
KV precision remain unchanged. This proposal changes the numerical reference, not production kernels.

## Coverage, provenance and implementation boundary

- All36 layers, all4 projections and production draft rows8/16/32 must pass. Include random and changed-input
  replay for predeclared numerical seeds20261124 and20261125, without reducing repetitions/sample counts.
- Include original-seed regression cases layer1/down_proj/M256 and layer16/down_proj/M32 as mandatory
  diagnostics and v4 numerical checks. M256 is not a production-supported row merely because this one layer
  passes it; whole-model coverage is required for every advertised row. Preserve the v2/v3 failure records.
- Use fresh output and explicit `proof_version=4`, `reference_policy=fp32_reconstructed_bf16_v4`, and the
  new metric key `fp32_reconstructed_bf16`; fingerprint all reference flags, tolerances, seeds and regressions.
  Keep the hardware packing format identity, but make the new proof schema fail closed in the legacy loader.
- Full-model artifact status requires all layers/production rows/new-seed cases and both old regressions
  PASS. A version-aware loader must validate the new policy explicitly before native integration. No
  conversion into a legacy dense_bf16 PASS or reuse of a partial legacy proof is allowed.
- Stage changes separately from active1.7B producers, or wait for their task boundary; no running source
  fingerprint is invalidated. V4 CPU/schema tests and independent reference checks precede any GPU rerun.

Even v4 PASS would establish standalone linear-kernel arithmetic only. Native strict greedy FAIL,
cache/emitted-path/accept-reject checks, W4-to-q runtime provenance and reasoning quality remain separate.
