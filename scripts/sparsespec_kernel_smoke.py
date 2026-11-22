"""D1 staging or GPU-only pinned-kernel smoke; no model weights are loaded."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.sparsespec_build import assert_compute_node, installed_native_files, stage_native

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = Path(os.environ["INSTALL_PREFIX"])
    native = stage_native(prefix, PROJECT / "code/third_party/SparseSpec/3rdparty/raft", installed_native_files())
    (args.out / "native_prefix.json").write_text(json.dumps(native, indent=2) + "\n")
    if args.stage_only:
        print(json.dumps(native, indent=2), flush=True)
        return
    assert_compute_node()
    import torch
    import flashinfer
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("D1 gate requires an allocated SM80 GPU (A100)")
    expected = PROJECT / "code/third_party/flashinfer-ai"
    if not Path(flashinfer.__file__).resolve().is_relative_to(expected.resolve()):
        raise RuntimeError(f"Wrong FlashInfer module: {flashinfer.__file__}")
    # Use the authors' reference-vs-customized persistent-attention check with
    # Qwen3-1.7B head geometry; this compiles, loads AND launches the real kernel.
    test_file = PROJECT / "code/third_party/SparseSpec/serve/tests/test-batch-topk-attention.py"
    spec = importlib.util.spec_from_file_location("d1_upstream_attention", test_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.run_attention_attention_check(batch_size=8, spec_stride=8, page_block_size=1,
                                         num_kv_heads=8, num_qo_heads=16, head_dim=128,
                                         test_dtype=torch.bfloat16, device="cuda")
    module.run_score_rematerialize_check(batch_size=8, spec_stride=8, page_block_size=1,
                                         num_kv_heads=8, num_qo_heads=16, head_dim=128,
                                         test_dtype=torch.bfloat16, device="cuda")
    from serve.attention.backend import BatchTopKWrapper
    topk = BatchTopKWrapper(MAX_TOTAL_VERIFY_KV_LEN=2048, MAX_DRAFT_KV_LEN=256)
    scores = torch.arange(2048, device="cuda", dtype=torch.float32).to(torch.float16).repeat(8, 1)
    indices = torch.arange(1024, device="cuda", dtype=torch.int32)
    i32 = lambda values: torch.tensor(values, device="cuda", dtype=torch.int32)
    _, selected = topk.run(scores, indices, i32([0]), i32([0]), i32([1024]), i32([128]), 1)
    expected_indices = torch.arange(896, 1024, device="cuda", dtype=torch.int32).expand(8, -1)
    torch.testing.assert_close(selected[0, :, :128].sort(-1).values, expected_indices, rtol=0, atol=0)
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    report = dict(gate="PASS", gpu=torch.cuda.get_device_name(), capability=[8, 0],
                  torch=torch.__version__, cuda=torch.version.cuda, flashinfer=flashinfer.__version__,
                  flashinfer_module=flashinfer.__file__, attention="upstream BF16 reference parity",
                  score_rematerialization="upstream BF16 reference parity", topk="8 heads / exact selected indices",
                  model_inference="not tested (D2)", peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  shared_memory_per_sm=props.shared_memory_per_multiprocessor,
                  shared_memory_per_block_optin=getattr(props, "shared_memory_per_block_optin", None))
    (args.out / "kernel_gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
