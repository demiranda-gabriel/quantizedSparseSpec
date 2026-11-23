# Approved v4 standalone Marlin gate

Claude's six conditions in coord/reviews/P2_marlin_v4_claude.md govern this implementation. The
authoritative reference is FP32 GEMM of the exact reconstructed BF16 weights with TF32 disabled,
then rounded to BF16. This approved rounding rule supersedes the earlier direct-FP32 proposal.
Numerical constants remain .01 relativeL2/.02relative+.02RMS; official .003/.005/.005 stays fixed.

Separate entry points scripts/check_marlin_draft_v4.py and marlin_gate_worker_v4.py preserve all
active legacy producer files. qspec/marlin_reference_v4.py defines the proof schema, reference
arithmetic and coverage validator. Raw output must equal official Marlin bitwise; changed-input
graph replay must equal eager bitwise. Exact reconstruction, independent code/scale round trips,
repack identity and persistent output checks remain. Default BF16 comparisons are reported as
non-gating diagnostics; their native/default arithmetic still supplies timing measurements.

Every projection/production row uses random and changed-input cases with the original seed and
predeclared seeds20261124/20261125. Original layer1/down_proj/M256 and layer16/down_proj/M32 cases
are mandatory regressions. The extra layer1 row256 regression does not advertise whole-model
row256 support. All36 layers must pass for the requested8/16/32 production rows.

Both independent probes must establish the reference-precision classification before an8B plan
is created. Their files and both retained v2/v3 failure logs are fingerprinted and cited in the
summary. Layer16 probe reproduces scaled1.241490 against default BF16, but raw/official and graph/
eager are bitwise equal, and raw/FP32-rounded passes(.177131 scaled/.00005083 relativeL2).
Layer1 likewise reproduces1.290327 against default BF16 and passes against FP32-rounded(.263001).

The new proof has proof_version4, an explicit reference_policy and fp32_bf16_reference metrics.
Legacy1.7B manifests/files remain untouched and valid under their original gate. The legacy
integration loader rejects the new numerical schema; version-aware integration validation is
required after v4 all-layer PASS. No8B native integration is authorized by a partial gate.

10 CPU tests PASS, including cancellation arithmetic/flag restoration, unchanged numeric bounds,
non-gating legacy failure, both mandatory regressions, seed coverage, official equality and probe
classification. Real8B CPU planning PASS for36 layers/3 rows, with live artifact hashes and both
probe prerequisites validated. GPU v4 numerical execution remains pending.

Prepared fresh output results/P2/marlin_gate_8b_fp32_v4; existing file hash cache was reused only
when source file stamps match. No prior gate result or weight artifact was reused. From final_project:

```sh
code/scripts/hqsub.sh P2_marlin8b_fp32_v4 hf 3 -- code/scripts/check_marlin_draft_v4.py --model Qwen/Qwen3-8B --layers all --rows 8,16,32 --out results/P2/marlin_gate_8b_fp32_v4 --max-seconds 2700
```

Repeat the identical command after allocation turnover to resume completed layers; maintain at
most3 jobs in flight. Each layer runs in direct native Python, without uv-syncing SparseSpec.
The CPU plan fingerprint is42d0d8f32888110a7fc3c7ce5e78b2dd56badaf34e289d594ede3d26eef89ece.
