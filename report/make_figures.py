"""Build the figures and the quoted numbers of the final report from the committed results. CPU only, seconds.

Usage, from the repository root:
    uv run --no-project --with matplotlib --with numpy python report/make_figures.py

Inputs (experiments/poster/data/): grid.csv (one row per run), accuracy.json (graded answers per run),
switching_gate.json (switching the draft while a workload runs). These are the same files the poster uses;
no number in the report comes from anywhere else.
Outputs (report/figures/): fig_*.pdf, fig_*.png, and report_values.json with every number the figures plot
and the report text quotes.

The script does its own aggregation and does not import poster/make_figures.py, so the two are independent
readings of the same table. Conventions shared with the poster: a speedup is tokens per second divided by
the tokens per second of the unmodified model run as a separate job with the same batch size, answer cap and
repeat (column ratio_all); the value of a configuration is the mean of its two repeats.
"""
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "experiments", "poster", "data"))
OUT = os.path.join(HERE, "figures")
MODEL = "Qwen3-8B"
TECH = ("q4", "sparse20", "q4_sparse20")
NAME = {"base": "full model", "q4": "4-bit weights", "sparse20": "sparse attention", "q4_sparse20": "4-bit + sparse"}
COL = {"base": "#7f7f7f", "q4": "#3B528B", "sparse20": "#21918C", "q4_sparse20": "#35B779"}
MRK = {"base": "D", "q4": "s", "sparse20": "^", "q4_sparse20": "o"}
PANELS = ((32, 1024), (16, 4096), (8, 8192))   # the three instrumented workloads
BATCHES, CAPS = (4, 8, 16, 24, 32), (1024, 2048, 4096, 8192, 16384)
FIT_LIMIT = 65536      # largest batch x cap measured for Qwen3-8B on the 40 GB A100
TEXTWIDTH = 5.5        # NeurIPS text width, inches
FS = 8

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS - 0.5,
    "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    "figure.constrained_layout.use": True, "lines.linewidth": 1.2, "lines.markersize": 3.8,
})
VALUES = {}


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(model=MODEL):
    rows = []
    for r in csv.DictReader(open(os.path.join(DATA, "grid.csv"))):
        if r["model"].split("/")[-1] != model:
            continue
        for c in r:
            if c not in ("model", "setting", "engine_commit", "validation", "run_dir"):
                r[c] = fnum(r[c])
        for c in ("batch", "cap", "k", "repeat"):
            r[c] = int(r[c]) if r[c] is not None else None
        rows.append(r)
    return rows


def speedups(rows):
    """(batch, cap, setting, k) -> list of ratio_all over repeats, measured runs only."""
    g = defaultdict(list)
    for r in rows:
        if r["setting"] in TECH and r["ratio_all"] is not None:
            g[(r["batch"], r["cap"], r["setting"], r["k"])].append(r["ratio_all"])
    return g


def best(g, cell, settings=TECH):
    """Best (mean speedup, setting, k, runs) of a workload among the given settings; complete repeat pairs only."""
    opts = [(float(np.mean(v)), s, k, v) for (b, c, s, k), v in g.items() if (b, c) == cell and s in settings and len(v) == 2]
    return max(opts) if opts else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=300)
    plt.close(fig)


def cap_label(c):
    return format(c, ",")


# ------------------------------------------------------------------------------------------------------
def fig_cost_accept(rows):
    """Left: time of one full-model step / time of one draft step at the three instrumented workloads
    (mean over the runs that carry step times). Right: tokens committed per round against draft length,
    mean over the runs of each draft and draft length in the nine workloads where all three drafts ran; dotted line k + 1."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    vals = {}
    w = 0.26
    for i, s in enumerate(TECH):
        ys = []
        for cell in PANELS:
            v = [r["t_base_step_ms"] / r["t_draft_step_ms"] for r in rows
                 if (r["batch"], r["cap"]) == cell and r["setting"] == s and r["t_draft_step_ms"]]
            ys.append(float(np.mean(v)))
            vals["b%d_c%d|%s" % (cell + (s,))] = {"mean": round(ys[-1], 3), "min": round(min(v), 3), "max": round(max(v), 3), "runs": len(v)}
        x = np.arange(len(PANELS)) + (i - 1) * w
        a1.bar(x, ys, w * 0.92, color=COL[s], label=NAME[s])
        for xx, y in zip(x, ys):
            a1.text(xx, y + 0.04, "%.2f" % y, ha="center", va="bottom", fontsize=FS - 1.5)
    a1.axhline(1, color="k", lw=0.7, ls=(0, (4, 2)))
    a1.set_xticks(range(len(PANELS)), ["batch %d\ncap %s" % (b, cap_label(c)) for b, c in PANELS])
    a1.tick_params(axis="x", length=0)
    a1.grid(axis="x", visible=False)
    a1.set_ylim(0, 2.75)
    a1.set_ylabel(r"$T_\mathrm{base}\,/\,T_\mathrm{draft}$")
    a1.set_title("(a) Speedup of one draft step", loc="left")
    VALUES["draft_cost"] = vals

    vals = {}
    # pooled over the nine workloads in which all three drafts were run, so the drafts are compared on equal terms
    common = {(r["batch"], r["cap"]) for r in rows if r["setting"] == "sparse20" and r["tokens_per_round"]}
    vals["workloads"] = len(common)
    for s in TECH:
        by = defaultdict(list)
        for r in rows:
            if r["setting"] == s and r["tokens_per_round"] and (r["batch"], r["cap"]) in common:
                by[r["k"]].append(r["tokens_per_round"])
        ks = sorted(by)
        a2.plot(ks, [np.mean(by[k]) for k in ks], color=COL[s], marker=MRK[s], label=NAME[s])
        vals[s] = {str(k): {"mean": round(float(np.mean(by[k])), 3), "runs": len(by[k])} for k in ks}
    kk = np.array([2, 7])
    a2.plot(kk, kk + 1, color="k", lw=0.7, ls=":", label=r"ceiling $k+1$")
    a2.set_xticks([2, 3, 4, 6, 7])
    a2.set_xlabel(r"draft length $k$")
    a2.set_ylabel(r"tokens per round $\mathbb{E}[R]$")
    a2.set_title("(b) Tokens committed per round", loc="left")
    h, l = a2.get_legend_handles_labels()
    a2.legend(h, l, loc="upper left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    VALUES["tokens_per_round"] = vals
    save(fig, "fig_cost_accept")


def fig_speedup_vs_k(rows):
    """End-to-end speedup against draft length at the three instrumented workloads. Points: mean of the two
    repeats; the vertical extent of a marker's bar is the two repeats. Star: best configuration."""
    g = speedups(rows)
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.85), sharey=True)
    vals = {}
    for ax, cell in zip(axes, PANELS):
        for s in TECH:
            ks = sorted(k for (b, c, ss, k) in g if (b, c) == cell and ss == s)
            m = [np.mean(g[cell + (s, k)]) for k in ks]
            ax.plot(ks, m, color=COL[s], marker=MRK[s], label=NAME[s])
            for k in ks:
                v = g[cell + (s, k)]
                ax.plot([k, k], [min(v), max(v)], color=COL[s], lw=0.8)
            vals["b%d_c%d|%s" % (cell + (s,))] = {str(k): [round(x, 4) for x in g[cell + (s, k)]] for k in ks}
        bm, bs, bk, _ = best(g, cell)
        ax.plot([bk], [bm], marker="*", ms=9, color="#d62728", mec="k", mew=0.4, zorder=5, ls="none")
        ax.annotate("%.2f$\\times$" % bm, (bk, bm), xytext=(-3, 6), textcoords="offset points", ha="right", fontsize=FS - 0.5)
        vals["b%d_c%d|best" % cell] = [bs, bk, round(bm, 4)]
        ax.axhline(1, color="k", lw=0.7, ls=(0, (4, 2)))
        ax.set_xticks([2, 3, 4, 6, 7])
        ax.set_xlabel(r"draft length $k$")
        ax.set_title("batch %d, cap %s" % (cell[0], cap_label(cell[1])))
    axes[0].set_ylabel("speedup over full model")
    axes[0].set_ylim(0.78, 1.56)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, handlelength=1.8, columnspacing=1.6)
    VALUES["speedup_vs_k"] = vals
    save(fig, "fig_speedup_vs_k")


def fig_regimes(rows):
    """Left: best draft, draft length and speedup of each measured workload; hatched cells do not fit in memory.
    Right: what adding sparse attention to the 4-bit draft changes, best 4-bit + sparse over best 4-bit of the
    same workload, against batch x cap. The shaded region is beyond the largest workload that fits."""
    g = speedups(rows)
    cells = sorted({(b, c) for (b, c, _, _) in g})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25), gridspec_kw={"width_ratios": [1.28, 1]})
    vals = {}
    light = {"q4": "#c9d3ea", "q4_sparse20": "#c5ebd6"}
    for i, b in enumerate(BATCHES):
        for j, c in enumerate(CAPS):
            if (b, c) in cells:
                bm, bs, bk, runs = best(g, (b, c))
                a1.add_patch(Rectangle((j, i), 1, 1, fc=light[bs], ec="w", lw=1.2))
                a1.text(j + 0.5, i + 0.60, "%.2f$\\times$" % bm, ha="center", va="center", fontsize=FS, fontweight="bold")
                a1.text(j + 0.5, i + 0.27, "$k=%d$" % bk, ha="center", va="center", fontsize=FS - 1.5)
                vals["b%d_c%d" % (b, c)] = {"setting": bs, "k": bk, "mean": round(bm, 4), "runs": [round(x, 4) for x in runs]}
            else:
                a1.add_patch(Rectangle((j, i), 1, 1, fc="#efefef", ec="w", lw=1.2, hatch="////", alpha=0.99))
                a1.patches[-1].set_edgecolor("#cfcfcf")
    a1.set_xlim(0, len(CAPS))
    a1.set_ylim(0, len(BATCHES))
    a1.set_xticks(np.arange(len(CAPS)) + 0.5, [cap_label(c) for c in CAPS])
    a1.set_yticks(np.arange(len(BATCHES)) + 0.5, [str(b) for b in BATCHES])
    a1.tick_params(length=0)
    a1.grid(False)
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.set_xlabel("answer cap (tokens)")
    a1.set_ylabel("batch size")
    a1.set_title("(a) Best draft per workload", loc="left")
    a1.legend(handles=[Patch(fc=light["q4"], label="4-bit weights"), Patch(fc=light["q4_sparse20"], label="4-bit + sparse"),
                       Patch(fc="#efefef", ec="#cfcfcf", hatch="////", label="does not fit in 40 GB")],
              loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
    VALUES["regime_map"] = vals

    vals = {}
    a2.axvspan(FIT_LIMIT * 1.18, FIT_LIMIT * 4, color="#efefef", lw=0)
    a2.text(FIT_LIMIT * 1.3, -9.2, "does not fit\nin 40 GB", fontsize=FS - 1, color="#555555", va="bottom", ha="left")
    a2.axhline(0, color="k", lw=0.7, ls=(0, (4, 2)))
    mk = {4: "o", 8: "s", 16: "^", 24: "D", 32: "v"}
    for (b, c) in cells:
        q, s = best(g, (b, c), ("q4",)), best(g, (b, c), ("q4_sparse20",))
        gain = 100.0 * (s[0] / q[0] - 1.0)
        a2.plot([b * c], [gain], marker=mk[b], ls="none", color=COL["q4_sparse20"] if gain > 0 else COL["q4"], mec="k", mew=0.4, ms=5)
        vals["b%d_c%d" % (b, c)] = {"tokens": b * c, "best_q4": round(q[0], 4), "k_q4": q[2], "best_q4_sparse": round(s[0], 4),
                                    "k_q4_sparse": s[2], "gain_percent": round(gain, 2)}
    a2.set_xscale("log", base=2)
    a2.set_xticks([4096, 8192, 16384, 32768, 65536, 131072], ["4k", "8k", "16k", "32k", "64k", "128k"])
    a2.set_xlim(3000, FIT_LIMIT * 3.2)
    a2.set_ylim(-10, 12)
    a2.set_xlabel(r"batch size $\times$ answer cap (tokens)")
    a2.set_ylabel("gain from adding sparse\nattention to 4-bit (%)")
    a2.set_title("(b) What sparse attention adds", loc="left")
    a2.legend(handles=[plt.Line2D([], [], ls="none", label="batch:")] +
              [plt.Line2D([], [], marker=mk[b], ls="none", color="w", mec="k", mew=0.5, ms=4.5, label=str(b)) for b in BATCHES],
              loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=6, handletextpad=0.0, columnspacing=0.5, handlelength=1.0)
    VALUES["sparse_gain"] = vals
    save(fig, "fig_regimes")


def fig_accuracy():
    """Left: what happens to the answers of the unmodified model at each answer cap (correct / finished but
    wrong / cut off at the cap), in the workload with the largest batch measured at that cap (written above the
    bar); markers: share correct with each draft in the same workload, pooled over draft lengths and repeats.
    Right: accuracy of each draft minus accuracy of the unmodified model, per measured workload with a cap of
    4,096 tokens or more; band: +-1 binomial standard error of one run of the unmodified model."""
    acc = [r for r in json.load(open(os.path.join(DATA, "accuracy.json"))) if r["model"] == MODEL and r["n"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.2), gridspec_kw={"width_ratios": [1.12, 1]})

    def pool(sel):
        n = sum(r["n"] for r in sel)
        return (n, sum(r["correct"] for r in sel), sum(r["truncated"] for r in sel), len(sel))

    vals = {}
    for j, c in enumerate(CAPS):
        bmax = max(r["batch"] for r in acc if r["cap"] == c)
        n, ok, cut, runs = pool([r for r in acc if (r["batch"], r["cap"], r["setting"]) == (bmax, c, "base")])
        p_ok, p_cut = 100.0 * ok / n, 100.0 * cut / n
        p_wrong = 100.0 - p_ok - p_cut
        a1.bar(j, p_ok, 0.62, color="#4d4d4d", label="correct" if j == 0 else None)
        a1.bar(j, p_wrong, 0.62, bottom=p_ok, color="#b5b5b5", label="finished, wrong" if j == 0 else None)
        a1.bar(j, p_cut, 0.62, bottom=p_ok + p_wrong, color="w", ec="#8a8a8a", lw=0.6, hatch="////", label="cut off at the cap" if j == 0 else None)
        a1.text(j, 103, str(bmax), ha="center", va="bottom", fontsize=FS - 0.5)
        vals["cap%d|base" % c] = {"n": n, "correct_pct": round(p_ok, 1), "wrong_pct": round(p_wrong, 1), "cut_off_pct": round(p_cut, 1),
                                  "runs": runs, "batch": bmax}
        for i, s in enumerate(TECH):
            sel = [r for r in acc if (r["batch"], r["cap"], r["setting"]) == (bmax, c, s)]
            if not sel:
                continue
            n, ok, cut, runs = pool(sel)
            a1.plot([j + (i - 1) * 0.17], [100.0 * ok / n], marker=MRK[s], color=COL[s], mec="w", mew=0.5, ms=4.6, ls="none",
                    label=NAME[s] if j == len(CAPS) - 1 else None, zorder=5)
            vals["cap%d|%s" % (c, s)] = {"n": n, "correct_pct": round(100.0 * ok / n, 1), "cut_off_pct": round(100.0 * cut / n, 1), "runs": runs}
    a1.text(-0.62, 103, "largest batch\nmeasured:", ha="right", va="bottom", fontsize=FS - 1.5, color="#333333")
    a1.set_xticks(range(len(CAPS)), [cap_label(c) for c in CAPS])
    a1.tick_params(axis="x", length=0)
    a1.grid(axis="x", visible=False)
    a1.set_xlim(-0.55, len(CAPS) - 0.45)
    a1.set_ylim(0, 100)
    a1.set_xlabel("answer cap (tokens)")
    a1.set_ylabel("answers (%)")
    a1.set_title("(a) Outcome of the answers", loc="left", pad=19)
    h, l = a1.get_legend_handles_labels()
    order = [l.index(x) for x in ("correct", "finished, wrong", "cut off at the cap", NAME["q4"], NAME["sparse20"], NAME["q4_sparse20"])]
    a1.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2,
              handlelength=1.3, columnspacing=1.0, handletextpad=0.4, labelspacing=0.25)
    VALUES["accuracy_by_cap"] = vals

    vals = {}
    cells = sorted({(r["batch"], r["cap"]) for r in acc if r["cap"] >= 4096}, key=lambda bc: (bc[1], -bc[0]))
    for x, (b, c) in enumerate(cells):
        base = [r for r in acc if (r["batch"], r["cap"], r["setting"]) == (b, c, "base")]
        n1 = base[0]["n"]
        pb = sum(r["correct"] for r in base) / sum(r["n"] for r in base)
        se = 100.0 * np.sqrt(pb * (1 - pb) / n1)
        a2.fill_between([x - 0.42, x + 0.42], -se, se, color="0.6", alpha=0.35, lw=0)
        vals["b%d_c%d|base" % (b, c)] = {"correct_pct": round(100 * pb, 1), "n_per_run": n1, "se_one_run": round(float(se), 1)}
        for i, s in enumerate(TECH):
            v = [100.0 * r["correct"] / r["n"] for r in acc if (r["batch"], r["cap"], r["setting"]) == (b, c, s)]
            if not v:
                continue
            sel = [r for r in acc if (r["batch"], r["cap"], r["setting"]) == (b, c, s)]
            m = 100.0 * sum(r["correct"] for r in sel) / sum(r["n"] for r in sel)
            xx = x + (i - 1) * 0.24
            a2.plot([xx, xx], [min(v) - 100 * pb, max(v) - 100 * pb], color=COL[s], lw=0.9)
            a2.plot([xx], [m - 100 * pb], marker=MRK[s], color=COL[s], mec="w", mew=0.5, ms=4.6, ls="none")
            vals["b%d_c%d|%s" % (b, c, s)] = {"correct_pct": round(m, 1), "diff_points": round(m - 100 * pb, 1),
                                              "min_run": round(min(v), 1), "max_run": round(max(v), 1), "runs": len(v)}
    a2.axhline(0, color="k", lw=0.7, ls=(0, (4, 2)))
    a2.set_xticks(range(len(cells)), ["%d\n%s" % (b, cap_label(c).replace(",096", "k").replace(",192", "k").replace("16,384", "16k")) for b, c in cells])
    a2.text(-0.75, -0.022, "batch\ncap", transform=a2.get_xaxis_transform(), ha="right", va="top", fontsize=FS - 0.5, linespacing=1.25)
    a2.tick_params(axis="x", length=0)
    a2.grid(axis="x", visible=False)
    a2.set_xlim(-0.6, len(cells) - 0.4)
    a2.set_ylim(-16, 16)
    a2.set_ylabel("draft $-$ full model\n(percentage points)")
    a2.set_title("(b) Accuracy change with a draft", loc="left", pad=19)
    VALUES["accuracy_diff"] = vals
    save(fig, "fig_accuracy")


def numbers(rows):
    """Numbers quoted in the text that no figure plots."""
    g = speedups(rows)
    # per-round time budget of the instrumented workloads (best draft length of each draft)
    tb = {}
    for cell in PANELS:
        for s in TECH:
            bm, _, bk, _ = best(g, cell, (s,))
            sel = [r for r in rows if (r["batch"], r["cap"], r["setting"], r["k"]) == cell + (s, bk) and r["t_draft_step_ms"]]
            d = {c: float(np.mean([r[c] for r in sel])) for c in ("t_base_step_ms", "t_draft_step_ms", "t_verify_ms", "t_other_ms", "tokens_per_round", "accept_rate")}
            rnd = bk * d["t_draft_step_ms"] + d["t_verify_ms"] + d["t_other_ms"]
            tb["b%d_c%d|%s" % (cell + (s,))] = {
                "k": bk, "speedup_measured": round(bm, 4), "tokens_per_round": round(d["tokens_per_round"], 3), "accept_rate": round(d["accept_rate"], 4),
                "t_base_ms": round(d["t_base_step_ms"], 2), "t_draft_ms": round(d["t_draft_step_ms"], 2), "t_verify_ms": round(d["t_verify_ms"], 2),
                "t_other_ms": round(d["t_other_ms"], 2), "round_ms": round(rnd, 2), "draft_share": round(bk * d["t_draft_step_ms"] / rnd, 3),
                "verify_share": round(d["t_verify_ms"] / rnd, 3), "other_share": round(d["t_other_ms"] / rnd, 3),
                "speedup_from_formula": round(d["tokens_per_round"] * d["t_base_step_ms"] / rnd, 4),
                "speedup_if_draft_free": round(d["tokens_per_round"] * d["t_base_step_ms"] / (d["t_verify_ms"] + d["t_other_ms"]), 3)}
    VALUES["time_budget"] = tb
    # choosing the draft once per workload, against one fixed draft (4-bit weights, k = 6) on the 15 workloads
    cells = sorted({(b, c) for (b, c, _, _) in g})
    fixed = {cell: float(np.mean(g[cell + ("q4", 6)])) for cell in cells}
    rule, oracle = [], []
    for cell in cells:
        # the rule fixes the draft length as well: 4-bit, k = 6 below 32,768 tokens of batch x cap; 4-bit + sparse,
        # k = 7 (k = 6 where 7 was not run) at or above. Same rule as poster panel 5.
        pick = ("q4", 6)
        if cell[0] * cell[1] >= 32768:
            pick = ("q4_sparse20", 7) if cell + ("q4_sparse20", 7) in g else ("q4_sparse20", 6)
        rule.append(100.0 * (float(np.mean(g[cell + pick])) / fixed[cell] - 1))
        oracle.append(100.0 * (best(g, cell)[0] / fixed[cell] - 1))
    sw = json.load(open(os.path.join(DATA, "switching_gate.json")))["rows"]
    VALUES["adaptive"] = {"workloads": len(cells), "rule_mean_gain_pct": round(float(np.mean(rule)), 2), "rule_max_gain_pct": round(max(rule), 2),
                          "best_per_workload_mean_gain_pct": round(float(np.mean(oracle)), 2),
                          "switching_mean_gain_pct": round(100 * float(np.mean([r["G"] for r in sw])), 2),
                          "switching_perfect_foresight_pct": round(100 * float(np.mean([r["oracle_headroom_H"] for r in sw])), 2),
                          "switching_traces": len(sw)}
    # sparse attention alone, range over draft lengths at the instrumented workloads
    VALUES["sparse_alone"] = {"b%d_c%d" % cell: [round(min(np.mean(v) for (b, c, s, k), v in g.items() if (b, c, s) == cell + ("sparse20",)), 3),
                                                  round(max(np.mean(v) for (b, c, s, k), v in g.items() if (b, c, s) == cell + ("sparse20",)), 3)] for cell in PANELS}
    # baseline throughput and context of every workload
    bl = defaultdict(list)
    for r in rows:
        if r["setting"] == "base" and r["tok_s_all"]:
            bl[(r["batch"], r["cap"])].append(r)
    VALUES["baseline"] = {"b%d_c%d" % cell: {"tok_s": round(float(np.mean([r["tok_s_all"] for r in v])), 2),
                                             "step_ms": round(float(np.mean([r["t_base_step_ms"] for r in v])), 3),
                                             "mean_context": round(float(np.mean([r["mean_context"] for r in v])), 1),
                                             "resident_tokens": round(cell[0] * float(np.mean([r["mean_context"] for r in v])))}
                          for cell, v in sorted(bl.items())}  # mean of the two repeats
    # repeat-to-repeat spread of the best configuration of each workload
    VALUES["repeat_spread_pct"] = {"b%d_c%d" % cell: round(100 * abs(best(g, cell)[3][0] - best(g, cell)[3][1]) / best(g, cell)[0], 1) for cell in cells}
    # Qwen3-1.7B
    g2 = speedups(load("Qwen3-1.7B"))
    VALUES["qwen3_1p7b"] = {"b%d_c%d|%s|k%d" % key: [round(x, 4) for x in v] + [round(float(np.mean(v)), 4)] for key, v in sorted(g2.items())}
    VALUES["runs"] = {"measured_8b": sum(1 for r in rows if r["tok_s_all"]), "measured_1p7b": sum(1 for r in load("Qwen3-1.7B") if r["tok_s_all"]),
                      "validation_pass": sum(1 for m in (MODEL, "Qwen3-1.7B") for r in load(m) if r["tok_s_all"] and "PASS" in r["validation"])}


if __name__ == "__main__":
    rows = load()
    fig_cost_accept(rows)
    fig_speedup_vs_k(rows)
    fig_regimes(rows)
    fig_accuracy()
    numbers(rows)
    os.makedirs(OUT, exist_ok=True)
    json.dump(VALUES, open(os.path.join(OUT, "report_values.json"), "w"), indent=1, sort_keys=True)
    print("wrote", OUT)
