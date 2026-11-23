"""SCENARIO ledger (PLAN.md Section 3 inputs; NOT a GO/CONTINUE test): S = E[R] / (v + k c + o).

Only E[R] and the vLLM BF16/W4 decode steps are measured; everything else is a stated scenario assumption.
Missing inputs are reported as missing (never silently 0 or 1). Timings are matched on k where they depend on k.
- t_T(b, L): vLLM BF16 decode step (results/C/vllm_bf16), t_Q(b, L): vLLM W4 g128 decode step (results/C/vllm_w4g128).
- KV-read slope kappa(b): fitted per batch from t_T(b, L) = a(b) + kappa(b) * L  (memory-bound attention cost).
- sparse attention: KV reads shrink from L to B = max(128, ceil(rho L)) + k tokens:
      t_S = t_T - kappa (L - B),   t_C = t_Q - kappa_Q (L - B)
- per-round overhead o (selection + verification scores), two scenarios:
      optimistic: o = 0 (fused engine kernels);  pytorch: o = select + score from results/C/components (unfused).
- verification v: scenario v = 1 (memory-bound k+1-token pass ~ one decode step). The vLLM prefill-API timing is not
  used (it is not the speculative verification cost).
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
        t[(d["batch"], d["context_len"], d["step"], d.get("k"))] = d["latency_ms"]
    return t


def load_components(path):
    c = {}
    for l in open(path):
        d = json.loads(l)
        c[(d["batch"], d["context_len"], d["step"], d.get("k"))] = d["latency_ms"]
    return c


def pooled_ER(summary_dirs, rho, min_budget=128):
    """(draft, bits, k, bucket) -> pooled E[R] over families (round-weighted). Only rows whose settings match the
    scenario (sparse budget rho / min budget, single model revision) are pooled; anything else aborts."""
    acc = defaultdict(lambda: [0.0, 0])
    revs = set()
    for sd in summary_dirs:
        rows = json.loads((Path(sd) / "E_R.json").read_text())["by_round_context"]
        for r in rows:
            revs.add(r["model_revision"])
            if r["draft"] != "quant" and (r["budget"] != rho or r["min_budget"] != min_budget):
                raise SystemExit(f"E[R] row with budget {r['budget']}/{r['min_budget']} != scenario {rho}/{min_budget}")
            if r["draft"] == "quant" and r["budget"] != 1.0:
                raise SystemExit("quant row with budget != 1.0")
            key = (r["draft"], r["bits"], r["k"], r["bucket"])
            acc[key][0] += r["E_R"] * r["n_rounds"]; acc[key][1] += r["n_rounds"]
    if len(revs) != 1:
        raise SystemExit(f"mixed model revisions in E[R] inputs: {revs}")
    return {k: v[0] / v[1] for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", default=[str(FP / "results/B/summary_pilot"), str(FP / "results/B/summary_k4")])
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--out", default=str(FP / "results/decision"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = load_timing(FP / "results/C/vllm_bf16_v2/timing.jsonl")
    Q = load_timing(FP / "results/C/vllm_w4g128_v2/timing.jsonl")
    C = load_components(FP / "results/C/components/components.jsonl")
    ER = pooled_ER(a.summaries, a.rho)

    def kappa(tab, b):
        pts = sorted((L, v) for (bb, L, s, _k), v in tab.items() if bb == b and s == "target")
        Ls, ts = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
        return np.polyfit(Ls, ts, 1)[0]                       # ms per token of context

    bucket_of = {1024: "short(<2k)", 4096: "mid(2-8k)", 16384: "long(>=8k)", 32768: "long(>=8k)"}
    drafts = [("sparse", "bf16"), ("quant", "gptq-w4g128"), ("combined", "gptq-w4g128")]
    rows = []
    for b in (1, 8):
        kT, kQ = kappa(T, b), kappa(Q, b)
        for L in (1024, 4096, 16384, 32768):
            tgt = lambda tab: next((v for (bb, LL, s2, _k), v in tab.items() if bb == b and LL == L and s2 == "target"), None)
            tT, tQ = tgt(T), tgt(Q)
            if tT is None or tQ is None:
                continue
            for k in (4, 8):
                B = min(L, max(128, math.ceil(a.rho * L))) + k
                cost = {"sparse": tT - kT * (L - B), "quant": tQ, "combined": tQ - kQ * (L - B)}
                sel, sco = C.get((b, L, "select", k)), C.get((b, L, "score", k))
                o_py = None if (sel is None or sco is None) else (sel + sco) / tT
                for d, bits in drafts:
                    er = ER.get((d, bits, k, bucket_of[L]))
                    if er is None:
                        rows.append(dict(b=b, L=L, k=k, draft=d, bits=bits, status="missing E[R]")); continue
                    c = cost[d] / tT
                    o = 0.0 if d == "quant" else o_py
                    rows.append(dict(b=b, L=L, k=k, draft=d, bits=bits, E_R=round(er, 3), c=round(c, 3),
                                     acceptance_context=bucket_of[L], context_is_extrapolated=L > 8818,
                                     S_scenario_v1_o0=round(er / (1 + k * c), 3),
                                     S_scenario_v1_o_pytorch=(round(er / (1 + k * c + o), 3) if o is not None
                                                              else "missing component timing"),
                                     status="scenario"))
    (out / "ledger.json").write_text(json.dumps(dict(label="SCENARIO ledger - not measured-cost results; not a decision test",
                                                     rows=rows), indent=2))
    lines = ["SCENARIO ledger (measured: E[R], vLLM BF16/W4 decode; assumed: sparse cost from fitted KV slope, v=1,",
             "o=0 or unfused-PyTorch select+score; acceptance contexts approximate, >8.8k extrapolated). NOT a GO test.",
             f"{'b':>2} {'L':>6} {'k':>2} {'draft':9s} {'E[R]':>5} {'c':>5} {'S(v1,o0)':>8} {'S(v1,oPy)':>9}  status"]
    for r in rows:
        if r["status"] != "scenario":
            lines.append(f"{r['b']:2d} {r['L']:6d} {r['k']:2d} {r['draft']:9s} {r['status']}"); continue
        op = r["S_scenario_v1_o_pytorch"]
        lines.append(f"{r['b']:2d} {r['L']:6d} {r['k']:2d} {r['draft']:9s} {r['E_R']:5.2f} {r['c']:5.2f} "
                     f"{r['S_scenario_v1_o0']:8.2f} {op if isinstance(op, str) else f'{op:9.2f}'}  "
                     f"{'EXTRAPOLATED' if r['context_is_extrapolated'] else ''}")
    (out / "ledger.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
