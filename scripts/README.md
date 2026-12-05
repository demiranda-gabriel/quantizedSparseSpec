# Entry points

These are the scripts that the poster's measurements execute, grouped by the order in which they are used.
`docs/setup.md` and `docs/reproduce.md` give the command lines. The first line of each file is a short
docstring; some of them carry internal task labels from development (P2, D1, T0.4), which can be ignored.

The files in this folder and in `qspec/` are byte-identical to git tag `poster-runs`, the state that
produced the results. Check with `git diff poster-runs -- qspec scripts`: it lists only files moved to
`archive/`. They were left untouched on purpose, because the engine's proof files record a hash of the
sources they were made with.

| Step | Script | What it does | Runs on |
|---|---|---|---|
| Data | `prepare_data.py` | Downloads and pins models, tokenizers and benchmark problems. | CPU |
| | `prepare_real_workload_8b.py` | Builds the fixed request list for Qwen3-8B from the same problems. | CPU |
| 4-bit weights | `quantize.py` | GPTQ quantization to 4 bits with llm-compressor. | GPU |
| | `densify.py` | Reconstructs 16-bit weights from the 4-bit ones, as the reference for the kernel proof. | GPU |
| Engine | `build_sparsespec.py` | Builds the SparseSpec engine and its kernels at pinned commits. | GPU node |
| | `sparsespec_kernel_smoke.py` | Kernel self-test called by the build. | GPU |
| | `check_sparsespec.py`, `sparsespec_check_worker.py` | Checks the unmodified engine: speculative against plain decoding. | GPU |
| Proofs | `check_marlin_draft_v4.py`, `marlin_gate_worker_v4.py` | Proves, layer by layer, that the 4-bit kernel computes what the weights say. | GPU |
| | `benchmark_native_scaling.py`, `benchmark_native_scaling_worker.py` | Proves the attention kernels at one draft length (`--unit capacity_kernel_gate`). | GPU |
| Measure | `run_isolated_jit.py` | Wrapper that gives a run its own compiled-kernel cache. | CPU |
| | `benchmark_real_8b.py` | **The benchmark.** Plans a run, starts one worker per setting, writes results. Handles both models. | CPU controller |
| | `real_8b_worker.py` | The GPU worker of one setting: loads the model, runs the engine loop. | GPU |
| | `benchmark_aligned_real.py`, `benchmark_aligned_real_modes.py`, `aligned_real_worker.py`, `aligned_real_modes_worker.py` | Earlier versions of the benchmark (Qwen3-1.7B only). The poster runs do not execute them, but `benchmark_real_8b.py` hashes them into every run's source fingerprint, so they must be present. | both |
| Validate | `trace_sparse_replay.py` | Reruns a few rounds of a finished run with full recording. | GPU |
| Validate | `diagnose_path_conditioned.py` | Summary of stored verification states; used by `trace_sparse_replay.py` in its optional stratified mode. | CPU |
| | `analyze_sparse_replay.py` | Replays the recorded accept and reject decisions on CPU. | CPU |
| | `check_real_modes_parity.py`, `analyze_real_components.py` | Compares two runs token by token; aggregates GPU timers by phase. | CPU |

`hqsub.sh` submits one command to our cluster's HyperQueue server. Elsewhere, run the `uv run ...` line it
contains directly on a GPU node.
