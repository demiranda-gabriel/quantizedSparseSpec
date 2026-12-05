# Engineering notes

These notes were written during development, one per piece of work, and are kept as written. They use the
project's internal task labels (P2, D1, "gate", "arm") and our cluster's job wrapper (`hqsub.sh`). Some
call a check "pending" that later ran. For the current state read `docs/method.md`, `docs/correctness.md`,
`docs/setup.md` and `docs/reproduce.md` first.

| Note | Subject |
|---|---|
| `sparsespec_build.md` | Building the engine and its GPU kernels at pinned commits. |
| `sparsespec_checks.md` | Checks of the unmodified engine: speculative against plain decoding. |
| `qwen3_8b_readiness.md` | Qwen3-8B: memory plan, why draft length 8 is rejected, preparation commands. |
| `marlin_draft_gate.md`, `marlin_reference_v4.md` | The proof that the 4-bit kernel computes what the weights say. |
| `w4_manifest_versions.md` | The two proof-file formats (Qwen3-1.7B and Qwen3-8B). |
| `aligned_w4_runner.md`, `P2_aligned_w4_integration.md` | How the 4-bit draft enters the engine, and the patch that does it. |
| `w4_full_and_loop_overhead.md` | The 4-bit draft with full attention and the first sampling-loop optimizations. |
| `aligned_real_workload.md`, `aligned_real_execution.md` | The fixed request list, refill rules, and the Qwen3-1.7B runner. |
| `native_scaling.md`, `native_phases.md` | Synthetic scaling runs and per-phase timing of the unmodified engine. |
| `data_and_grading.md` | Pinned datasets and the answer grader. |
