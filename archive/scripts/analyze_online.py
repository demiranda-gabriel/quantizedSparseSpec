"""B3 analysis: E[R] per experiment setting and ROUND-context bucket, problem-level bootstrap CIs.

Cells are keyed by the immutable settings (draft, bits, k, budget, min_budget, model revision, dataset family) and
by the context length of each ROUND (round.context_len), not the segment start. A separate segment-start table is
emitted and labeled as such. Insufficient data -> null CI with a status (strict JSON, no NaN).

Usage: uv run --project code/envs/hf python code/scripts/analyze_online.py --runs results/B/online_pilot --out results/B/summary
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BUCKETS = [(0, 2048, "short(<2k)"), (2048, 8192, "mid(2-8k)"), (8192, 10 ** 9, "long(>=8k)")]


def bucket(ctx: int) -> str:
    for lo, hi, name in BUCKETS:
        if lo <= ctx < hi:
            return name
    raise ValueError(ctx)


def family(ds: str) -> str:
    return "aime" if ds.startswith("aime") else "math"


def boot(groups: dict, n_boot=2000, seed=0):
    keys = sorted(groups)
    app = np.array([groups[k][0] for k in keys], float)
    rnd = np.array([groups[k][1] for k in keys], float)
    est = float(app.sum() / rnd.sum()) if rnd.sum() else None
    if len(keys) < 2 or est is None:
        return est, None, None, "insufficient_problems"
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(keys), len(keys))
        bs.append(app[idx].sum() / max(rnd[idx].sum(), 1))
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    segs = []
    for r in a.runs:
        segs += [json.loads(p.read_text()) for p in sorted((Path(r) / "segments").glob("*.json"))]
    by_round = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    by_start = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for s in segs:
        setting = (s["draft"], s["bits"], s["k"], s["budget"], s["min_budget"], s["model_revision"], family(s["dataset"]))
        for r in s["rounds"]:
            g = by_round[setting + (bucket(r["context_len"]),)][s["problem_id"]]
            g[0] += r["n_appended"]; g[1] += 1
        g = by_start[setting + (bucket(s["context_start"]),)][s["problem_id"]]
        g[0] += s["appended"]; g[1] += s["n_rounds"]

    def table(cells, label):
        rows = []
        for key, groups in sorted(cells.items(), key=lambda kv: str(kv[0])):
            est, lo, hi, status = boot(groups)
            draft, bits, k, budget, minb, rev, fam, b = key
            rows.append(dict(binning=label, draft=draft, bits=bits, k=k, budget=budget, min_budget=minb,
                             model_revision=rev, family=fam, bucket=b, n_problems=len(groups),
                             n_rounds=int(sum(v[1] for v in groups.values())), E_R=est, ci_lo=lo, ci_hi=hi,
                             status=status))
        return rows

    rows = table(by_round, "round_context")
    rows_start = table(by_start, "segment_start")
    (out / "E_R.json").write_text(json.dumps(dict(by_round_context=rows, by_segment_start=rows_start), indent=2))
    fmt = lambda r: (f"{r['draft']:9s} {r['bits']:12s} k={r['k']} rho={r['budget']} {r['family']:4s} {r['bucket']:11s} "
                     f"nP={r['n_problems']:3d} rounds={r['n_rounds']:5d}  E[R]={r['E_R']:.2f}  "
                     + (f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]" if r["ci_lo"] is not None else f"({r['status']})"))
    txt = "E[R] by ROUND context (primary)\n" + "\n".join(fmt(r) for r in rows) + \
          "\n\nE[R] by SEGMENT START (secondary)\n" + "\n".join(fmt(r) for r in rows_start) + "\n"
    (out / "E_R.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
