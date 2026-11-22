"""Decision ledger (PLAN.md Section 3): predicted speedup S = E[R] / (v + k c + o) per draft, regime and k.

Costs are MODELED FROM MEASURED COMPONENTS (label every output that way):
- t_T(b, L): vLLM BF16 decode step (results/C/vllm_bf16), t_Q(b, L): vLLM W4 g128 decode step (results/C/vllm_w4g128).
- KV-read slope kappa(b): fitted per batch from t_T(b, L) = a(b) + kappa(b) * L  (memory-bound attention cost).
- sparse attention: KV reads shrink from L to B = max(128, ceil(rho L)) + k tokens:
      t_S = t_T - kappa (L - B),   t_C = t_Q - kappa_Q (L - B)
- per-round overhead o (selection + verification scores), two scenarios:
      optimistic: o = 0 (fused engine kernels);  pytorch: o = select + score from results/C/components (unfused).
- verification v: optimistic v = 1 (memory-bound k+1-token pass ~ one decode step); the vLLM prefill-path 'verify'
  measurement is reported separately as a pessimistic bound (it skips CUDA graphs).
E[R] from the online pilot (results/B/summary_*), pooled over MATH+AIME per round-context bucket:
short -> L=1024, mid -> L=4096, long -> L=16384 (and 32768).
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[2]


def load_timing(path):
    t = {}
    for l in open(path):
        d = json.loads(l)
        t[(d["batch"], d["context_len"], d["step"])] = d["latency_ms"]
    return t


def load_components(path):
    c = {}
    for l in open(path):
        d = json.loads(l)
        c[(d["batch"], d["context_len"], d["step"])] = d["latency_ms"]
    return c


def pooled_ER(summary_dirs):
    """(draft, bits, k, bucket) -> pooled E[R] over families (round-weighted)."""
    acc = defaultdict(lambda: [0.0, 0])
    for sd in summary_dirs:
        rows = json.loads((Path(sd) / "E_R.json").read_text())["by_round_context"]
        for r in rows:
            key = (r["draft"], r["bits"], r["k"], r["bucket"])
            acc[key][0] += r["E_R"] * r["n_rounds"]; acc[key][1] += r["n_rounds"]
    return {k: v[0] / v[1] for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", default=[str(FP / "results/B/summary_pilot"), str(FP / "results/B/summary_k4")])
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--out", default=str(FP / "results/decision"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = load_timing(FP / "results/C/vllm_bf16/timing.jsonl")
    Q = load_timing(FP / "results/C/vllm_w4g128/timing.jsonl")
    C = load_components(FP / "results/C/components/components.jsonl")
    ER = pooled_ER(a.summaries)

    def kappa(tab, b):
        pts = sorted((L, tab[(b, L, "target")]) for (bb, L, s) in tab if bb == b and s == "target")
        Ls, ts = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
        return np.polyfit(Ls, ts, 1)[0]                       # ms per token of context

    bucket_of = {1024: "short(<2k)", 4096: "mid(2-8k)", 16384: "long(>=8k)", 32768: "long(>=8k)"}
    drafts = [("sparse", "bf16"), ("quant", "gptq-w4g128"), ("combined", "gptq-w4g128")]
    rows = []
    for b in (1, 8):
        kT, kQ = kappa(T, b), kappa(Q, b)
        for L in (1024, 4096, 16384, 32768):
            if (b, L, "target") not in T or (b, L, "target") not in Q:
                continue
            tT, tQ = T[(b, L, "target")], Q[(b, L, "target")]
            for k in (4, 8):
                B = min(L, max(128, math.ceil(a.rho * L))) + k
                cost = {"sparse": tT - kT * (L - B), "quant": tQ, "combined": tQ - kQ * (L - B)}
                o_py = (C.get((b, L, "select"), 0.0) + C.get((b, L, "score"), 0.0)) / tT
                v_pess = T.get((b, L, "verify"), tT) / tT
                for d, bits in drafts:
                    er = ER.get((d, bits, k, bucket_of[L]))
                    if er is None:
                        continue
                    c = cost[d] / tT
                    o = 0.0 if d == "quant" else o_py
                    rows.append(dict(b=b, L=L, k=k, draft=d, bits=bits, E_R=round(er, 3), c=round(c, 3),
                                     S_optimistic=round(er / (1 + k * c), 3),
                                     S_pytorch_overhead=round(er / (1 + k * c + o), 3),
                                     S_pessimistic_verify=round(er / (v_pess + k * c + o), 3)))
    (out / "ledger.json").write_text(json.dumps(dict(label="modeled from measured components", rows=rows), indent=2))
    lines = ["Predicted speedup over BF16 target-only decoding — MODELED FROM MEASURED COMPONENTS",
             "(E[R] online pilot; c from vLLM BF16/W4 decode + fitted KV slope; optimistic: v=1,o=0)",
             f"{'b':>2} {'L':>6} {'k':>2} {'draft':9s} {'E[R]':>5} {'c':>5} {'S_opt':>6} {'S_pyOv':>6} {'S_pessV':>7}"]
    for r in rows:
        lines.append(f"{r['b']:2d} {r['L']:6d} {r['k']:2d} {r['draft']:9s} {r['E_R']:5.2f} {r['c']:5.2f} "
                     f"{r['S_optimistic']:6.2f} {r['S_pytorch_overhead']:6.2f} {r['S_pessimistic_verify']:7.2f}")
    (out / "ledger.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
