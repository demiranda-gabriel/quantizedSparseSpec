"""B3 analysis: E[R] per draft and context bucket with problem-level bootstrap CIs (PLAN.md B3, Section 3).

Reads segments.jsonl + rounds.jsonl from accept_online.py runs; optionally a C2 timing table to turn E[R] into
predicted speedups S = E[R] / (v + k c + o) with costs from the same regime (labeled by source).

Usage: uv run --project code/envs/hf python code/scripts/analyze_online.py --runs results/B/online_pilot --out results/B/summary
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bucket(ctx: int) -> str:
    return "short(<2k)" if ctx < 2048 else ("mid(2-8k)" if ctx < 8192 else "long(>=8k)")


def boot_ci(groups: dict, n_boot=2000, seed=0):
    """groups: problem_id -> list of (appended, rounds). Ratio estimator resampled by problem."""
    keys = list(groups)
    rng = np.random.default_rng(seed)
    app = np.array([sum(a for a, _ in groups[k]) for k in keys], float)
    rnd = np.array([sum(r for _, r in groups[k]) for k in keys], float)
    est = app.sum() / max(rnd.sum(), 1)
    if len(keys) < 2:
        return est, float("nan"), float("nan")
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(keys), len(keys))
        bs.append(app[idx].sum() / max(rnd[idx].sum(), 1))
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    segs = []
    for r in a.runs:
        p = Path(r) / "segments.jsonl"
        if p.exists():
            segs += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    cells = defaultdict(lambda: defaultdict(list))
    for s in segs:
        key = (s["draft"], s["bits"], s["k"], bucket(s["context_start"]))
        cells[key][s["problem_id"]].append((s["appended"], s["rounds"]))

    rows = []
    for (draft, bits, k, b), groups in sorted(cells.items()):
        est, lo, hi = boot_ci(groups)
        rows.append(dict(draft=draft, bits=bits, k=k, bucket=b, n_problems=len(groups),
                         n_rounds=int(sum(r for g in groups.values() for _, r in g)),
                         E_R=est, ci_lo=lo, ci_hi=hi, ci_halfwidth_rel=(hi - lo) / 2 / est if est else None))
    (out / "E_R.json").write_text(json.dumps(rows, indent=2))
    hdr = f"{'draft':9s} {'bits':12s} {'k':>2s} {'bucket':11s} {'nP':>3s} {'rounds':>6s}  E[R]   95% CI"
    lines = [hdr] + [f"{r['draft']:9s} {r['bits']:12s} {r['k']:2d} {r['bucket']:11s} {r['n_problems']:3d} "
                     f"{r['n_rounds']:6d}  {r['E_R']:.2f}  [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]" for r in rows]
    (out / "E_R.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
