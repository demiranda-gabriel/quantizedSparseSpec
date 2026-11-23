"""Rejection analysis (PLAN B3/E4, diagnostic): where do drafts disagree with the BF16 target?

From offline overlap files (scripts/overlap_offline.py): per draft, mean beta by (i) target-entropy bins, (ii) token class
(self-verification / hesitation words vs other), (iii) context position bins. Problem-clustered bootstrap CIs.
beta_t = sum_x min(p_t, q_t) is the expected acceptance probability at position t on target-generated prefixes; it is a
diagnostic, not E[R].

Usage: uv run --project code/envs/hf python code/scripts/analyze_overlap.py --runs results/B/overlap_pilot --out results/B/overlap_summary
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SELF_VERIFICATION = ["wait", "Wait", "hmm", "Hmm", "alternatively", "Alternatively", "check", "verify", "double",
                     "actually", "Actually", "mistake", "recheck", "re-examine", "But"]
ENT_BINS = [0, 0.1, 0.5, 1.0, 2.0, 1e9]
POS_BINS = [0, 1024, 2048, 4096, 8192, 1e9]


def boot_mean(groups, n=2000, seed=0):
    keys = sorted(groups)
    s = np.array([groups[k][0] for k in keys]); c = np.array([groups[k][1] for k in keys])
    est = float(s.sum() / c.sum()) if c.sum() else None
    if len(keys) < 2 or est is None:
        return est, None, None
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        i = rng.integers(0, len(keys), len(keys)); bs.append(s[i].sum() / max(c[i].sum(), 1))
    return est, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from qspec.runio import manifest_revision
    tok = AutoTokenizer.from_pretrained(a.model, revision=manifest_revision(a.model))
    sv_ids = set()
    for w in SELF_VERIFICATION:
        for v in (w, " " + w):
            ids = tok(v, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                sv_ids.add(ids[0])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    n_files = 0
    roots = sorted({str(Path(r).resolve()) for r in a.runs})          # duplicate roots counted once
    cfgs = {r: json.loads((Path(r) / "run_config.json").read_text()) for r in roots}
    ident = lambda c: (c["model"], c["model_revision"], json.dumps(c["sampling"], sort_keys=True), c["min_budget"],
                       c.get("traces_config_fingerprint"))
    if len({ident(c) for c in cfgs.values()}) != 1:
        raise SystemExit(f"incompatible run configs across --runs: {[ident(c) for c in cfgs.values()]}")
    if len({c.get("grid") for c in cfgs.values()}) != 1:
        raise SystemExit("incompatible offline grids across --runs")
    export_fp = {}                                                   # per-bits quantized export must be identical
    for c in cfgs.values():
        for bits, e in (c.get("quant_exports") or {}).items():
            if export_fp.setdefault(bits, e["fingerprint"]) != e["fingerprint"]:
                raise SystemExit(f"quant export for {bits} differs across --runs")
    seen, traces_per_problem = {}, defaultdict(set)
    for r in roots:
        for p in sorted((Path(r) / "traces").glob("*.json")):
            d = json.loads(p.read_text())
            sig = (d["trace_hash"], d["problem_id"], d["dataset"], d["sample_idx"], d["draft"], d["bits"], d["k"],
                   d["budget"], d["model_revision"])
            if d["obs_id"] in seen:
                if seen[d["obs_id"]] != sig:
                    raise SystemExit(f"conflicting artifacts for obs_id {d['obs_id']}: {seen[d['obs_id']]} vs {sig}")
                continue                                                   # identical duplicate: count once
            seen[d["obs_id"]] = sig; n_files += 1
            key0 = (d["draft"], d["bits"], d["k"], d["budget"])
            pid = (d["dataset"], d["problem_id"])                           # cluster = PROBLEM (samples pooled)
            traces_per_problem[key0 + pid].add(d["sample_idx"])
            beta, ent, tid, ctx = (np.array(d[x], dtype=float) for x in ("beta", "target_entropy", "token_id", "context_len"))
            n = len(beta)
            if not (len(ent) == len(tid) == len(ctx) == n) or not np.all(np.isfinite(beta)) or not np.all(np.isfinite(ent)) \
                    or np.any(beta < -1e-6) or np.any(beta > 1 + 1e-6):
                raise SystemExit(f"invalid arrays in {p}")
            for lo, hi in zip(ENT_BINS[:-1], ENT_BINS[1:]):
                m = (ent >= lo) & (ent < hi)
                c = cells[key0 + ("entropy", f"[{lo},{hi})")][pid]; c[0] += beta[m].sum(); c[1] += int(m.sum())
            sv = np.isin(tid, list(sv_ids))
            for lab, m in (("self_verification", sv), ("other", ~sv)):
                c = cells[key0 + ("token_class", lab)][pid]; c[0] += beta[m].sum(); c[1] += int(m.sum())
            for lo, hi in zip(POS_BINS[:-1], POS_BINS[1:]):
                m = (ctx >= lo) & (ctx < hi)
                c = cells[key0 + ("context", f"[{int(lo)},{int(hi) if hi < 1e9 else 'inf'})")][pid]
                c[0] += beta[m].sum(); c[1] += int(m.sum())
            c = cells[key0 + ("all", "all")][pid]; c[0] += beta.sum(); c[1] += len(beta)
    rows = []
    for key, groups in sorted(cells.items(), key=lambda kv: str(kv[0])):
        groups = {g: v for g, v in groups.items() if v[1] > 0}
        if not groups:
            continue
        est, lo, hi = boot_mean(groups)
        n_tr = sum(len(traces_per_problem[key[:4] + g]) for g in groups)
        rows.append(dict(draft=key[0], bits=key[1], k=key[2], budget=key[3], axis=key[4], bin=key[5],
                         n_problems=len(groups), n_traces=n_tr, n_positions=int(sum(v[1] for v in groups.values())),
                         mean_beta=est, ci_lo=lo, ci_hi=hi))
    (out / "overlap_summary.json").write_text(json.dumps(dict(files=n_files, self_verification_token_ids=sorted(sv_ids),
                                                              label="offline overlap diagnostic, not E[R]", rows=rows), indent=2))
    lines = ["Offline overlap beta (diagnostic; teacher-forced fixed-k grid; not E[R])"]
    for r in rows:
        ci = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if r["ci_lo"] is not None else ""
        lines.append(f"{r['draft']:9s} {r['bits']:12s} {r['axis']:12s} {r['bin']:16s} n={r['n_positions']:7d} "
                     f"beta={r['mean_beta']:.3f} {ci}")
    (out / "overlap_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
