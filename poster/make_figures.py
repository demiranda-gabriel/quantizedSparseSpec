"""Build every figure of the poster from the committed results table. CPU only, a few seconds.

Usage, from the repository root:
    uv run --no-project --with matplotlib --with numpy python poster/make_figures.py [--only fig_accept,fig_accuracy]

Inputs (all in experiments/poster/data/):
    grid.csv             one row per run (written by experiments/poster/build_table.py)
    accuracy.json        graded answers per run (written by experiments/poster/accuracy.py)
    switching_gate.json  gains of switching the draft while a workload runs (panel 5, second group)
Outputs, in poster/figures/: <name>.pdf, <name>.png (300 dpi) and <name>_values.json, the numbers that were plotted.
experiments/poster/verify.py compares those numbers with the claims printed on the poster.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "experiments", "poster", "data"))
# Combinations that do not fit in GPU memory (40 GB A100, Qwen3-8B). Measured: batch 32 at 2,048 tokens needs
# 73,664-73,792 KV-cache pages against 72,654 available (the capacity check of the engine). The measured cells at
# batch x cap = 65,536 tokens (16 x 4,096, 8 x 8,192, 4 x 16,384) are at the limit, so every cell with a larger
# product is labelled "does not fit" as well; those were not tried.
NOT_FITTING = {("Qwen3-8B", 32, 2048)}
FIT_LIMIT_TOKENS = 65536


def does_not_fit(model, b, c):
    return (model, b, c) in NOT_FITTING or (model == "Qwen3-8B" and b * c > FIT_LIMIT_TOKENS)

TECH = ("q4", "sparse20", "q4_sparse20")
NAME = {"base": "base model", "q4": "4-bit weights", "sparse20": "sparse attention (20%)",
        "q4_sparse20": "4-bit + sparse"}
COL = {"base": "#7f7f7f", "q4": "#3B528B", "sparse20": "#21918C", "q4_sparse20": "#35B779"}  # viridis 0.25/0.50/0.67, as in poster.tex
MRK = {"base": "D", "q4": "s", "sparse20": "^", "q4_sparse20": "o"}

# Every figure is included in the poster at POSTER_SCALE times its native size, so text set at FS points
# prints at FS * POSTER_SCALE = 34 pt, the poster's body size. Do not pass a width when including.
FS = 13.6
W2, W3, W3H = 5.5, 6.8, 3.25  # native widths (in): column 2, column 3, half of column 3
POSTER_SCALE = 2.5
from matplotlib import font_manager as _fm
for _f in sorted(os.listdir(os.path.join(HERE, "fonts"))):
    if _f.endswith(".ttf"):
        _fm.fontManager.addfont(os.path.join(HERE, "fonts", _f))
plt.rcParams.update({
    "font.family": "Lato", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    "figure.constrained_layout.use": True, "lines.linewidth": 2.0, "lines.markersize": 7,
})


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, model):
    rows = []
    for r in csv.DictReader(open(path)):
        if r["model"].split("/")[-1] != model:
            continue
        for c in r:
            if c not in ("model", "setting", "engine_commit", "validation", "run_dir"):
                r[c] = num(r[c])
        for c in ("batch", "cap", "k", "repeat"):
            r[c] = int(r[c]) if r[c] is not None else None
        rows.append(r)
    return rows


def save(fig, name, a, values):
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, name + a.suffix + "." + ext), dpi=300)
    plt.close(fig)
    json.dump(values, open(os.path.join(a.out, name + a.suffix + "_values.json"), "w"), indent=1)


def legend_handles(settings, line=True):
    return [plt.Line2D([], [], color=COL[s], marker=MRK[s], ls="-" if line else "none", label=NAME[s]) for s in settings]


# 1 ---------------------------------------------------------------------------------------
def fig_draft_cost(rows, a):
    """Base step time / draft step time (speedup of one draft step), one group of bars per measured cell."""
    base = defaultdict(list)  # (batch, cap) -> base step times
    for r in rows:
        if r["t_base_step_ms"]:
            base[(r["batch"], r["cap"])].append(r["t_base_step_ms"])
    pts = defaultdict(list)  # (cell, tech) -> cost
    ctx = defaultdict(list)
    for r in rows:
        if r["setting"] not in TECH or not r["t_draft_step_ms"]:
            continue
        cell = (r["batch"], r["cap"])
        b = r["t_base_step_ms"] or (np.mean(base[cell]) if base[cell] else None)
        if b:
            pts[(cell, r["setting"])].append(b / r["t_draft_step_ms"])
            if r["mean_context"]:
                ctx[cell].append(r["mean_context"])
    if not pts:
        print("fig_draft_cost: no draft/base step times; skipped")
        return
    cells = sorted({c for c, _ in pts}, key=lambda c: (np.mean(ctx[c]) if ctx[c] else c[1], c[1]))
    fig, ax = plt.subplots(figsize=(W2, 2.45))
    vals = {}
    w = 0.26
    for i, s in enumerate(TECH):
        xs, ys = [], []
        for j, c in enumerate(cells):
            if pts.get((c, s)):
                xs.append(j + (i - 1) * w)
                ys.append(float(np.mean(pts[(c, s)])))
                vals["batch%d_cap%d|%s" % (c[0], c[1], s)] = {"mean": round(ys[-1], 4), "n": len(pts[(c, s)]),
                                                             "min": round(min(pts[(c, s)]), 4), "max": round(max(pts[(c, s)]), 4)}
        if xs:
            ax.bar(xs, ys, w * 0.92, color=COL[s], label=NAME[s])
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.03, "%.2f" % y, ha="center", va="bottom", fontsize=FS)
    ax.axhline(1, color=COL["base"], lw=1.2, ls="--")
    ax.set_xticks(range(len(cells)), ["batch %d\n≤ %s tokens" % (c[0], format(c[1], ",")) for c in cells])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(v) for v in pts.values()) * 1.18)
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("step speedup\nover base model")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, handlelength=0.9, columnspacing=0.8, handletextpad=0.4)
    save(fig, "fig_draft_cost", a, vals)


# 2 ---------------------------------------------------------------------------------------
# The six light-load workloads (batch 4 and 8, added last) ran only two of the three drafts at three draft lengths.
# Panel 2 pools the nine workloads where all three drafts were run, so that each curve averages the same workloads.
LIGHT_LOAD = {(8, 1024), (8, 2048), (4, 1024), (4, 2048), (4, 4096), (4, 8192)}


def fig_accept(rows, a):
    """Tokens gained per round against draft length, pooled over the nine workloads with all three drafts."""
    d = defaultdict(list)
    for r in rows:
        if (r["batch"], r["cap"]) in LIGHT_LOAD:
            continue
        if r["setting"] in TECH and r["k"] and r["tokens_per_round"]:
            d[(r["setting"], r["k"])].append(r["tokens_per_round"])
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    ks_all = sorted({k for _, k in d})
    ax.plot(ks_all, [k + 1 for k in ks_all], color="#999999", lw=1.6, ls=":", zorder=1, label="all drafts accepted")
    vals = {}
    off = {"q4": -0.12, "sparse20": 0.0, "q4_sparse20": 0.12}
    for s in TECH:
        ks = sorted(k for s2, k in d if s2 == s)
        if not ks:
            continue
        for k in ks:
            ax.scatter([k + off[s]] * len(d[(s, k)]), d[(s, k)], s=20, color=COL[s], alpha=0.5, lw=0, zorder=3)
        m = [np.mean(d[(s, k)]) for k in ks]
        ax.plot([k + off[s] for k in ks], m, color=COL[s], marker=MRK[s], label=NAME[s], zorder=4)
        vals[s] = {k: {"mean": round(v, 3), "n": len(d[(s, k)])} for k, v in zip(ks, m)}
    ax.set_xticks(range(min(ks_all), max(ks_all) + 1))
    ax.set_xlabel("draft length")
    ax.set_ylabel("tokens gained per round")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="outside right center", ncol=1, handlelength=1.4, labelspacing=0.9)
    save(fig, "fig_accept", a, vals)


# 3 ---------------------------------------------------------------------------------------
PANELS = ((32, 1024), (16, 4096), (8, 8192))


def speedups(rows, batch, cap):
    d = defaultdict(list)
    for r in rows:
        if r["batch"] == batch and r["cap"] == cap and r["setting"] in TECH and r["k"] and r["ratio_all"]:
            d[(r["setting"], r["k"])].append(r["ratio_all"])
    return d


def fig_speedup_vs_k(rows, a):
    fig, grid = plt.subplots(2, 2, figsize=(W2, 3.8), sharey=True)
    axs, lax = [grid[0, 0], grid[0, 1], grid[1, 0]], grid[1, 1]
    vals = {}
    alld = [speedups(rows, b, c) for b, c in PANELS]
    allv = [v for d in alld for vs in d.values() for v in vs] or [1.0]
    lo, hi = min(0.9, min(allv) - 0.05), max(allv) + 0.08
    ks_all = sorted({k for d in alld for _, k in d}) or [4, 6]
    present = set()
    for ax, (b, c), d in zip(axs, PANELS, alld):
        ax.axhline(1, color=COL["base"], lw=1.2, ls="--")
        best = max(d, key=lambda key: np.mean(d[key])) if d else None
        pv = {}
        for s in TECH:
            ks = sorted(k for s2, k in d if s2 == s)
            if not ks:
                continue
            present.add(s)
            for k in ks:
                ax.vlines(k, min(d[(s, k)]), max(d[(s, k)]), color=COL[s], lw=1.2, alpha=0.6)
                ax.scatter([k] * len(d[(s, k)]), d[(s, k)], s=16, color=COL[s], alpha=0.6, lw=0)
            m = [np.mean(d[(s, k)]) for k in ks]
            ax.plot(ks, m, color=COL[s], marker=MRK[s], ms=6.5)
            pv[s] = {k: [round(v, 4) for v in d[(s, k)]] for k in ks}
        if best:
            bm = np.mean(d[best])
            ax.plot(best[1], bm, marker="*", ms=17, mfc="none", mec="k", mew=1.3, ls="none")
            ax.annotate("%.2f×" % bm, (best[1], bm), xytext=(0, 11), textcoords="offset points",
                        ha="center", fontsize=FS, fontweight="bold")
        if not d:
            ax.text(0.5, 0.5, "not measured yet", transform=ax.transAxes, ha="center", color="#888888")
        ax.set_title("batch %d, ≤ %s tokens" % (b, format(c, ",")))
        ax.set_xticks(ks_all)
        ax.set_xlim(min(ks_all) - 0.6, max(ks_all) + 0.6)
        vals["batch%d_cap%d" % (b, c)] = {"runs": pv, "best": list(best) + [round(float(np.mean(d[best])), 4)] if best else None}
    axs[0].set_ylim(lo, hi + 0.2)
    axs[2].set_xlabel("draft length")
    fig.supylabel("speedup over base model", fontsize=FS)
    lax.axis("off")
    handles = legend_handles([s for s in TECH if s in present]) + [
        plt.Line2D([], [], color=COL["base"], lw=1.2, ls="--", label="base model"),
        plt.Line2D([], [], marker="*", ms=17, mfc="none", mec="k", mew=1.3, ls="none", label="best setting")]
    lax.legend(handles=handles, loc="center", handlelength=1.6, labelspacing=0.7, borderaxespad=0)
    save(fig, "fig_speedup_vs_k", a, vals)


# 4 ---------------------------------------------------------------------------------------
def fig_regime_map(rows, a):
    batches = sorted({r["batch"] for r in rows if r["ratio_all"] and r["cap"]}, reverse=True)
    caps = sorted({r["cap"] for r in rows if r["ratio_all"] and r["cap"]})
    grid = np.full((len(batches), len(caps)), np.nan)
    lab = {}
    vals = {}
    for i, b in enumerate(batches):
        for j, c in enumerate(caps):
            d = speedups(rows, b, c)
            if not d:
                continue
            best = max(d, key=lambda key: np.mean(d[key]))
            v = float(np.mean(d[best]))
            grid[i, j] = v
            lab[(i, j)] = (best, v, min(d[best]), max(d[best]))
            vals["batch%d_cap%d" % (b, c)] = {"setting": best[0], "k": best[1], "mean": round(v, 4),
                                              "runs": [round(x, 4) for x in d[best]]}
    fig, ax = plt.subplots(figsize=(W3, 0.74 * len(batches) + 0.55))
    # Colour encodes the winning configuration, not the speedup: hue = draft type (same colours as the
    # other panels), shade = draft length (longer draft = darker). The speedup stays as the bold number.
    def cell_colour(s, k):
        base = np.array(matplotlib.colors.to_rgb(COL[s]))
        w = {7: 0.0, 6: 0.28, 5: 0.42, 4: 0.58, 3: 0.70, 2: 0.80}.get(k, 0.0)
        return tuple(base * (1 - w) + w)
    ax.grid(False)
    ax.set_xlim(-0.5, len(caps) - 0.5)
    ax.set_ylim(len(batches) - 0.5, -0.5)
    for i, b in enumerate(batches):
        for j, c in enumerate(caps):
            if (i, j) in lab:
                (s, k), v, lo, hi = lab[(i, j)]
                rgba = cell_colour(s, k)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=rgba, ec="white", lw=2.5))
                txt = "white" if (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) < 0.55 else "black"
                ax.text(j, i - 0.27, "%.2f×" % v, ha="center", va="center", fontsize=FS, fontweight="bold", color=txt)
                ax.text(j, i + 0.15, "%s\ndraft %d" % (NAME[s].replace("sparse attention (20%)", "sparse 20%"), k), ha="center", va="center", fontsize=FS, color=txt)
            else:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#f4f4f4", ec="none"))
                ax.text(j, i, "does not\nfit" if does_not_fit(a.model, b, c)
                        else "not\nmeasured", ha="center", va="center", fontsize=FS, color="#999999")
    ax.set_xticks(range(len(caps)), [format(c, ",") for c in caps])
    ax.set_yticks(range(len(batches)), [str(b) for b in batches])
    ax.set_xticks(np.arange(len(caps) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(batches) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2.5)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("answer cap (tokens)")
    ax.set_ylabel("batch size (requests)")
    save(fig, "fig_regime_map", a, vals)


# 6 ---------------------------------------------------------------------------------------
def fig_adaptive(rows, a):
    """How much adapting the draft buys. Top: chosen once per workload, gain over one draft everywhere
    (this grid). Bottom: switched while running, gain over the best fixed draft (28 Nov runs, earlier engine)."""
    e3 = json.load(open(os.path.join(DATA, "switching_gate.json")))["rows"]
    FIXED, RULE_LIMIT = ("q4", 6), 32768
    cells = sorted({(r["batch"], r["cap"]) for r in rows if r["ratio_all"] and r["cap"]})
    rule, best = [], []
    for b, c in cells:
        m = {key: float(np.mean(v)) for key, v in speedups(rows, b, c).items()}
        if FIXED not in m:
            continue
        pick = ("q4_sparse20", 7) if b * c >= RULE_LIMIT else FIXED
        if pick not in m:
            pick = ("q4_sparse20", 6)
        rule.append(100 * (m[pick] / m[FIXED] - 1))
        best.append(100 * (max(m.values()) / m[FIXED] - 1))
    bars = (  # (label, key for the values file, values, solid?, show runs?)
        ("simple rule", "simple rule on batch × length", rule, True, False),
        ("upper limit", "best draft per workload (limit)", best, False, False),
        ("real controller", "real controller", [100 * r["G"] for r in e3], True, True),
        ("upper limit", "perfect controller (limit)", [100 * r["oracle_headroom_H"] for r in e3], False, True),
    )
    heads = {0: "Choose once per workload", 2: "Switch while running"}
    # Hand-placed axes: row labels sit left of the bars, group headings start at the figure's left edge, and there
    # is no x axis (every bar carries its value), so each of the six rows gets the full height.
    fig = plt.figure(figsize=(W3H, 2.6), layout="none")
    ax = fig.add_axes([0.40, 0.02, 0.59, 0.96])
    vals, y, XMAX = {"cells": len(rule)}, 0.0, 4.9
    for i, (lab, key, v, solid, runs) in enumerate(bars):
        if i in heads:
            y -= 0.35 if i else 0
            ax.annotate(heads[i], xy=(0.01, y), xycoords=(fig.transFigure, ax.transData), ha="left", va="center",
                        fontsize=FS, fontweight="bold", annotation_clip=False)
            y -= 1.0
        mean = float(np.mean(v))
        ax.plot([0, 0], [y - 0.5, y + 0.5], color="0.3", lw=1.2, solid_capstyle="butt")  # zero line, bar rows only
        ax.annotate(lab, xy=(-0.2, y), xycoords="data", ha="right", va="center", fontsize=FS, annotation_clip=False)
        ax.barh(y, mean, 0.5, color=COL["q4"] if solid else "white", ec=COL["q4"], lw=1.6)
        if runs:
            ax.scatter(v, [y] * len(v), s=22, color="k", zorder=3, lw=0)
        ax.text(max(mean, max(v) if runs else mean) + 0.12, y, "+%.1f%%" % mean, ha="left", va="center", fontsize=FS, fontweight="bold")
        vals[key] = {"mean": round(mean, 2), "min": round(float(min(v)), 2), "max": round(float(max(v)), 2)}
        y -= 1.0
    ax.set_xlim(0, XMAX)
    ax.set_ylim(y + 0.45, 0.55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(visible=False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "fig_adaptive", a, vals)


# 7 ---------------------------------------------------------------------------------------
def fig_accuracy(rows, a):
    """Share of the scored answers graded correct, full model against each draft, at the three workloads with
    answers long enough to finish (cap >= 4,096). Bars: mean over runs (draft lengths and repeats); whiskers:
    lowest and highest run. Data: accuracy.json, written by experiments/poster/accuracy.py from the stored grades."""
    acc = [r for r in json.load(open(a.accuracy)) if r["model"] == a.model and r["n"]]
    cells = ((16, 4096), (8, 8192), (4, 16384))
    order = ("base", "q4", "sparse20", "q4_sparse20")
    fig, ax = plt.subplots(figsize=(W3H, 2.6))
    vals, wd = {}, 0.2
    for i, (b, c) in enumerate(cells):
        for j, s in enumerate(order):
            v = [100.0 * r["correct"] / r["n"] for r in acc if (r["batch"], r["cap"], r["setting"]) == (b, c, s)]
            if not v:
                continue
            x = i + (j - 1.5) * wd
            if s == "base":
                # sampling noise of one run: binomial standard error of the share correct on n problems
                n = [r["n"] for r in acc if (r["batch"], r["cap"], r["setting"]) == (b, c, s)][0]
                m = np.mean(v)
                se = 100.0 * np.sqrt(m / 100.0 * (1 - m / 100.0) / n)
                ax.fill_between([i - 2.15 * wd, i + 2.15 * wd], m - se, m + se, color="0.55", alpha=0.35, lw=0, zorder=3)
                ax.plot([i - 2.15 * wd, i + 2.15 * wd], [m, m], color="k", lw=1.0, ls=(0, (4, 2)), zorder=4)
                vals["batch%d_cap%d|noise_se" % (b, c)] = round(float(se), 1)
            ax.bar(x, np.mean(v), wd * 0.92, color=COL[s])
            if s != "base":
                ax.plot([x, x], [min(v), max(v)], color="k", lw=1.3)
            vals["batch%d_cap%d|%s" % (b, c, s)] = {"mean": round(float(np.mean(v)), 1), "min": round(min(v), 1),
                                                    "max": round(max(v), 1), "runs": len(v)}
    ax.set_xticks(range(len(cells)), ["batch %d\n≤ %s" % (b, format(c, ",")) for b, c in cells])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_ylabel("correct answers (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[s]) for s in order]
    fig.legend(handles, ["full model", "4-bit", "sparse", "4-bit + sparse"],
               loc="outside lower center", ncol=2, fontsize=FS, handlelength=0.9, columnspacing=0.6, handletextpad=0.4)
    save(fig, "fig_accuracy", a, vals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?", default=os.path.join(DATA, "grid.csv"))
    ap.add_argument("--accuracy", default=os.path.join(DATA, "accuracy.json"),
                    help="graded answers per run; pass your own when you pass your own grid (see accuracy.py)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    ap.add_argument("--draft-batch", type=int, default=None)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rows = load(a.grid, a.model)
    print(len(rows), "rows for", a.model)
    for f in (fig_draft_cost, fig_accept, fig_speedup_vs_k, fig_regime_map, fig_adaptive, fig_accuracy):
        if not a.only or f.__name__ in a.only.split(","):
            f(rows, a)
            print("done", f.__name__)
