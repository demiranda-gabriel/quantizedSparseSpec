"""C2 component ledger (PLAN.md C2): measured PyTorch implementation points for the sparse-draft components.

Per (batch b, context L), for one decoder layer of Qwen3-1.7B (Hq=16, Hkv=8, d=128), scaled x28 layers:
  attn_dense   decode attention (q_len=1) over L keys (SDPA, BF16)
  attn_sparse  gather of B = max(128, ceil(rho*L)) (+k recent) keys per KV head + SDPA over them
  select       top-k over [b, Hkv, L] scores
  score        verification scores: exact probabilities of k+1 queries over L keys, mean over rows
These are *measured implementation points* (PyTorch kernels), not a fused-engine cost and not upper bounds.
Usage: uv run --project code/envs/hf python code/scripts/bench_components.py --out results/C/components
"""

import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec_archive.costmodel import QWEN3_1P7B, memory_feasible  # noqa: E402
from qspec.schemas import Provenance, TimingRecord, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--contexts", default="1024,4096,16384,32768")
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    m = QWEN3_1P7B
    Hq, Hkv, d, NL = m.heads, m.kv_heads, m.head_dim, m.layers
    dev = "cuda"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    prov = Provenance(model_id=m.name, model_revision="shape-only", quant_config="bf16", engine="torch",
                      engine_version=torch.__version__, code_commit=os.popen(
                          f"git -C {Path(__file__).resolve().parents[1]} rev-parse --short HEAD").read().strip(), seed=0)

    def bench(fn):
        for _ in range(5):
            fn()
        ts = []
        for _ in range(a.repeats):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        return ts[len(ts) // 2], ts[len(ts) // 10], ts[-1 - len(ts) // 10]

    recs = []
    for L in [int(x) for x in a.contexts.split(",")]:
        for b in [int(x) for x in a.batches.split(",")]:
            if not memory_feasible(m, b, L):
                continue
            if b * Hkv * L * d * 2 * 2 > 8e9:      # one layer's K+V must fit comfortably
                continue
            K = torch.randn(b, Hkv, L, d, device=dev, dtype=torch.bfloat16)
            V = torch.randn_like(K)
            q1 = torch.randn(b, Hq, 1, d, device=dev, dtype=torch.bfloat16)
            qk = torch.randn(b, Hq, a.k + 1, d, device=dev, dtype=torch.bfloat16)
            B = min(L, max(128, math.ceil(a.rho * L))) + a.k
            idx = torch.randint(0, L, (b, Hkv, B, 1), device=dev).expand(-1, -1, -1, d)
            scores = torch.rand(b, Hkv, L, device=dev, dtype=torch.float16)

            def dense():
                F.scaled_dot_product_attention(q1, K, V, enable_gqa=True)

            def sparse():
                Ks, Vs = torch.gather(K, 2, idx), torch.gather(V, 2, idx)
                F.scaled_dot_product_attention(q1, Ks, Vs, enable_gqa=True)

            def select():
                torch.topk(scores, B - a.k, dim=-1)

            def score():
                Kr = K.repeat_interleave(Hq // Hkv, dim=1)
                p = (torch.matmul(qk.float(), Kr.float().transpose(-1, -2)) * d ** -0.5).softmax(-1)
                p.reshape(b, Hkv, Hq // Hkv, a.k + 1, L).mean(dim=(2, 3))

            for step, fn in [("attn_dense", dense), ("attn_sparse", sparse), ("select", select), ("score", score)]:
                try:
                    med, p10, p90 = bench(fn)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); continue
                recs.append(TimingRecord(prov, "torch", m.name, "bf16", "sparse" if step != "attn_dense" else "dense",
                                         b, L, a.k, step, med * NL, p10 * NL, p90 * NL, a.repeats, gpu,
                                         torch.cuda.max_memory_allocated() / 1e9))
                print(f"b={b} L={L} {step}: {med * NL:.3f} ms (x{NL} layers)", flush=True)
            del K, V; torch.cuda.empty_cache()
    write_jsonl(out / "components.jsonl", recs, append=False)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
