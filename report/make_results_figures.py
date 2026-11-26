"""Figures for results_report.tex (short report).
Run: uv run --no-project --with matplotlib --with numpy python make_results_figures.py
Sources: results/C/vllm*/timing.jsonl (4-bit alone, vLLM decode step),
results/P2/native_scaling_512k_m70 and aligned_w4* (sparse and combined, native engine, model device time),
results/B/summary_* (acceptance, HF emulation), results/P2/*real*/real_summary.json (engine, real prompts).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "figures")
C_SPARSE, C_Q, C_BOTH = "#1f77b4", "#2ca02c", "#e6550d"
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "figure.constrained_layout.use": True,
})
BM = {1: ("v", ":"), 4: ("v", ":"), 8: ("o", "-"), 16: ("s", "--"), 32: ("^", "-."), 64: ("D", "-")}


def vllm(tag):
    out = {}
    for line in open(os.path.join(ROOT, f"results/C/{tag}/timing.jsonl")):
        d = json.loads(line)
        if d["step"] == "target":
            out[(d["batch"], d["context_len"])] = d["latency_ms"]
    return out


def native(root):
    """(batch, context, arm) -> mean model device ms of the normal step or of the draft step."""
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results/P2", root, "*", "result.json"))):
        r = json.load(open(f))
        if r.get("status") != "measured":
            continue
        u, ph = r["unit"], r["phases"]
        if u["k"] not in (4, 8) or (u["k"] == 4 and "8b" not in root):
            continue
        arm = u.get("arm") or ("bf16_full" if u["mode"] == "full" else "bf16_sparse_" + u["scheduler"])
        if arm.endswith("_greedy"):
            continue
        arm = arm.replace("_naive", "")
        key = "target" if "target" in ph else "draft"
        out[(u["batch"], u["context"], arm)] = ph[key]["model_device_ms"]["mean"]
    return out


GRID = "results/P4_astra/step_grid_report.json"  # copy in the repository: results_summary/p4_20261126/step_grid_report.json


def step_speedups():
    """Base step / fast step, model forward time on the GPU, all fast models in the same engine.
    Synthetic prompts at a fixed initial context; rows are matched within one plan by the grid report."""
    res = {"1.7B": {"q": {}, "sparse": {}, "both": {}}, "8B": {"q": {}, "sparse": {}, "both": {}}}
    name = {"w4_full": "q", "bf16_sparse": "sparse", "w4_sparse": "both"}
    for r in json.load(open(os.path.join(ROOT, GRID)))["rows"]:
        if r["status"] == "measured" and r["arm"] in name and r.get("ratio"):
            m = "8B" if "8" in str(r["model"]).upper().replace("1.7", "").replace("1P7", "") else "1.7B"
            res[m][name[r["arm"]]][(r["batch"], r["context"])] = r["ratio"]
    return res


def fig_step():
    res = step_speedups()
    json.dump({m: {v: {f"b{b}_L{L}": round(x, 3) for (b, L), x in sorted(d.items())} for v, d in vv.items()}
               for m, vv in res.items()}, open(os.path.join(OUT, "step_speedups.json"), "w"), indent=1)
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6), sharey=True)
    names = (("q", "4-bit weights alone", C_Q), ("sparse", "sparse attention alone", C_SPARSE),
             ("both", "both combined", C_BOTH))
    for r, m in enumerate(("1.7B", "8B")):
        for c, (v, title, col) in enumerate(names):
            ax = axs[r, c]
            d = res[m][v]
            for b in sorted({k[0] for k in d}):
                pts = sorted((L, x) for (bb, L), x in d.items() if bb == b)
                mk, ls = BM[b]
                ax.plot([np.log2(p[0]) for p in pts], [p[1] for p in pts], marker=mk, ls=ls, color=col, ms=4.5,
                        lw=1.3, label=f"batch {b}")
            ax.axhline(1, color="k", lw=0.7, ls="--")
            ax.set_xlim(9.6, 15.4)
            ax.set_xticks([10, 11, 12, 13, 14, 15], ["1k", "2k", "4k", "8k", "16k", "32k"])
            ax.set_ylim(0.8, 6.0)
            ax.set_title(f"Qwen3-{m}: {title}", fontsize=8.8)
            ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.2)
            if r == 1:
                ax.set_xlabel("context length (tokens)")
        axs[r, 0].set_ylabel("base step time / fast step time")
    fig.savefig(os.path.join(OUT, "res_step.pdf"))
    plt.close(fig)


def alpha(ER, k):
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        if (1 - mid ** (k + 1)) / (1 - mid) < ER:
            lo = mid
        else:
            hi = mid
    return lo


def fig_accept():
    # (label, k, {variant: E[R] or None})
    groups = [
        ("1.7B emulation\nshort context", 8, {"q": 7.38, "sparse": 7.99, "both": 6.91}),
        ("1.7B emulation\n2-3k context", 8, {"q": 7.60, "sparse": 6.83, "both": 6.38}),
        ("1.7B emulation\n12-16k context", 8, {"q": 7.61, "sparse": 7.34, "both": 6.76}),
        ("1.7B engine\nreal prompts", 8, {"q": 7.456, "sparse": 6.790, "both": 6.317}),
        ("8B engine\nreal prompts", 4, {"q": 4.715, "sparse": 4.454, "both": 4.375}),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(groups))
    tab = {}
    for i, (v, lab, col) in enumerate((("q", "4-bit weights alone", C_Q), ("sparse", "sparse attention alone", C_SPARSE),
                                       ("both", "both combined", C_BOTH))):
        for j, (g, k, d) in enumerate(groups):
            xx = x[j] + (i - 1) * 0.27
            if d[v] is None:
                ax.text(xx, 0.853, "not\nmeasured", ha="center", va="bottom", fontsize=6.5, color=col, rotation=90)
                continue
            a = alpha(d[v], k)
            tab[f"{g}|{v}"] = round(a, 4)
            ax.bar(xx, a, 0.27, color=col, label=lab if j == 0 else None)
            ax.text(xx, a + 0.004, f"{100 * a:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0.85, 1.0)
    ax.set_yticks([0.85, 0.9, 0.95, 1.0], ["85%", "90%", "95%", "100%"])
    ax.set_ylabel("implied per-token acceptance")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    json.dump(tab, open(os.path.join(OUT, "acceptance_alpha.json"), "w"), indent=1)
    fig.savefig(os.path.join(OUT, "res_accept.pdf"))
    plt.close(fig)


# End-to-end speedups (all-slot tokens per second / base model). Each entry is a list of runs.
# 8B: optimized engine, results/P3_astra/integrated_report.md plus results/P4/{int_8192_b8_r2c,b20_*}.
# 1.7B: optimized loop, results/P4_astra/real_1p7b_report.md (k=8, answers up to 16,384 tokens).
EFFECTIVE = {
    "1.7B": (["batch 8", "batch 16"],
             {"q": [[0.8430, 0.8309], [0.7981, 0.8137]],
              "sparse": [[0.9243, 0.9284], [1.0731, 1.0712]],
              "both": [[1.0177, 1.0123], [1.1146, 1.1619]]}),
    "8B": (["4,096 tokens\nbatch 8", "4,096 tokens\nbatch 16", "8,192 tokens\nbatch 8"],
           {"q": [[1.2895, 1.2864], [1.1700, 1.1694], [1.2590, 1.2603]],
            "sparse": [[0.8643, 0.8613], [0.8790, 0.8775], [0.9153, 0.9187]],
            "both": [[1.2776, 1.2720], [1.2090, 1.2008], [1.3286, 1.3296]],
            "both20": [[1.3050, 1.3042], [1.2405, 1.2408], [1.3559, 1.3410]]}),
}
EFF_TITLE = {"1.7B": "Qwen3-1.7B (k=8, answers up to 16,384 tokens)", "8B": "Qwen3-8B (k=4), by answer cap and batch"}
SERIES = (("q", "4-bit weights alone", C_Q), ("sparse", "sparse attention alone (5%)", C_SPARSE),
          ("both", "both, 5% of context", C_BOTH), ("both20", "both, 20% of context", C_BOTH))


def fig_effective():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, gridspec_kw={"width_ratios": [2, 4]})
    for ax, m in zip(axs, ("1.7B", "8B")):
        groups, data = EFFECTIVE[m]
        ser = [t for t in SERIES if t[0] in data]
        w = 0.8 / len(ser)
        x = np.arange(len(groups))
        for i, (v, lab, col) in enumerate(ser):
            for j, vals in enumerate(data[v]):
                xx = x[j] + (i - (len(ser) - 1) / 2) * w
                mval = float(np.mean(vals))
                ax.bar(xx, mval, w, color=col, label=lab if j == 0 else None, edgecolor="white", linewidth=0.4,
                       hatch="///" if v == "both20" else None)
                ax.plot([xx] * len(vals), vals, "k_", ms=7, mew=1.1)
                ax.text(xx, max(vals) + 0.02, f"{mval:.2f}", ha="center", fontsize=7)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_xticks(x, groups)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(EFF_TITLE[m], fontsize=8.8)
    axs[0].set_ylim(0, 1.72)
    axs[0].set_ylabel("tokens per second / base model")
    axs[1].legend(frameon=False, ncol=2, loc="upper center", fontsize=7.2, columnspacing=1.0, handlelength=1.4)
    fig.savefig(os.path.join(OUT, "res_effective.pdf"))
    plt.close(fig)


# Share of the context each request attends to (sparse budget). 100% = full attention.
# Original engine, batch 8, results/P3/real_8b_*; ratio to the base model of the same answer cap.
BUDGET = {
    4096: {"x": [5, 10, 20, 40, 100],
           "sparse": ([0.869, 0.882, 0.907, 0.921, 1.0], [4.454, 4.546, 4.707, 4.850, None]),
           "both": ([1.224, 1.248, 1.263, 1.259, 1.260], [4.366, 4.464, 4.570, 4.669, 4.715])},
    8192: {"x": [5, 20, 100],
           "sparse": ([0.930, 0.961, 1.0], [4.483, 4.741, None]),
           "both": ([1.298, 1.320, 1.254], [4.399, 4.608, 4.728])},
}


def fig_budget():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for cap, (ls, mk) in ((4096, ("-", "o")), (8192, ("--", "s"))):
        d = BUDGET[cap]
        for v, col, lab in (("sparse", C_SPARSE, "full-precision weights"), ("both", C_BOTH, "4-bit weights")):
            for ax, vals, conv in ((axs[0], d[v][0], lambda t: t), (axs[1], d[v][1], lambda t: 100 * alpha(min(t, 4.99999), 4))):
                pts = [(np.log2(xx), conv(t)) for xx, t in zip(d["x"], vals) if t is not None]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ls=ls, color=col, ms=4.5, lw=1.3,
                        label=f"{lab}, answers up to {cap:,}")
    for ax in axs:
        ax.set_xticks(np.log2([5, 10, 20, 40, 100]), ["5%", "10%", "20%", "40%", "100%\n(full attention)"])
        ax.set_xlabel("share of the context the fast model attends to")
    axs[0].axhline(1, color="k", lw=0.7, ls="--")
    axs[0].set_ylabel("tokens per second / base model")
    axs[0].set_ylim(0.8, 1.4)
    axs[1].set_ylabel("implied per-token acceptance (%)")
    axs[1].set_ylim(92, 99)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=2, loc="outside upper center")
    fig.savefig(os.path.join(OUT, "res_budget.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_step()
    fig_accept()
    fig_effective()
    fig_budget()
    print(open(os.path.join(OUT, "step_speedups.json")).read())
    print(open(os.path.join(OUT, "acceptance_alpha.json")).read())
