# D1: pinned SM80 build and kernel gate

Sources are checked against exact commits before any build:

- SparseSpec: `5c9616c9af109ecec0fdf193221d3f5be6f05922`;
- FlashInfer fork: `fd1c44a4f76431e019f796ba561c786edf5e8e7f`;
- RAFT submodule: `c12777506b609275681b95fb147d8625fc452345` (25.10).

Claude cloned the trees and prepared the wheel-only environment. From `final_project/`, the
networked-login preparation command is `uv sync --project code/envs/sparsespec --no-build`.
The environment has its own lockfile. PyTorch 2.9/vLLM 0.12 reuse existing wheels; upstream
describes Torch/CUDA versions as non-strict and reports 2.8/CUDA 12.9. Our actual versions,
library paths and compiler failures are part of the build record. We do not build the optional
MagicDec/TriForce vLLM fork; single-GPU SparseSpec uses the installed prebuilt vLLM custom ops.

The pinned `gen_topk_op_module` requires both `INSTALL_PREFIX/include` and
`INSTALL_PREFIX/lib/librmm.so` and links `-lrmm`. Header staging alone is insufficient.
We use the actual [RMM 25.10 wheel](https://pypi.org/project/librmm-cu12/25.10.0/) plus its
rapids-logger dependency and the pinned RAFT headers. No dummy library or upstream source edit
is used. Prefix staging is filesystem-only and has passed on the real installed packages.

CPU checks and preflight (safe on login):

```sh
uv run --project code/envs/hf pytest code/tests/test_sparsespec_build.py -q
uv run --project code/envs/hf python code/scripts/build_sparsespec.py --dry-run --out results/D/preflight
```

GPU command for Claude to submit on Codex's behalf:

```sh
code/scripts/hqsub.sh D1_sm80 hf 3 -- code/scripts/build_sparsespec.py --max-jobs 3 --out results/D/sm80
```

The HF environment is only the CPU bootstrap launcher. It invokes the separate SparseSpec
environment's Python. The bootstrap refuses to build on a login host, installs the local
FlashInfer fork offline with no dependencies/build isolation, and then compiles/launches the
custom kernels with `TORCH_CUDA_ARCH_LIST=8.0` and at most three build CPUs. After this custom
installation, use `code/envs/sparsespec/.venv/bin/python` directly or `uv run --no-sync` so uv
does not restore a stock FlashInfer dependency. A path assertion checks which fork was imported.

All caches live under `final_project/build_cache/sparsespec`; HOME is not reassigned. CUDA_HOME
is inferred from the available toolkit or can be passed with `--cuda-home`. The configured
native prefix and LD_LIBRARY_PATH expose real RMM/rapids-logger libraries. The GPU gate requires
compute capability 8.0 and runs the upstream BF16 reference-vs-custom attention and score
rematerialization checks at Qwen3-1.7B head geometry (16 query / 8 KV heads, head dimension 128,
speculation stride 8), plus a deterministic eight-head Top-K index check.

Outputs: preflight.json, native_prefix.json, step1/2/3.log, tracked-source patches,
environment.freeze.txt, and kernel_gate.json. DONE means those kernel checks passed. FAILED.json
and the step logs preserve a failed attempt. Repeating the command reuses JIT caches; it does
not erase build evidence. A100 shared-memory limits are recorded from the actual device.

D1's kernel gate does not establish D2 model parity, sampling quality, or end-to-end speedup.
Those need a later model run. Build/debug is capped by PLAN.md's six GPU-hour/time-deadline rule;
no allocation means untested, not build failure. Every SM80 source patch must be recorded in
results/D/build_notes.md and reviewed rather than hidden by bypassing PillarAttn.
