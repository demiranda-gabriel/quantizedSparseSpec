"""Figures for phase2_report.tex. All numbers are copied from audited review files
under coord/reviews/ (file named next to each block) or read from audit artefacts.
Run: uv run --no-project --with matplotlib --with numpy python make_figures.py
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

C_FULL, C_SPARSE, C_W4, C_AUX = "#7f7f7f", "#1f77b4", "#e6550d", "#2ca02c"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.2f}", dy=0.01, size=7.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=size)


# ---------------------------------------------------------------- Phase 1
def fig_phase1():
    # results/decision_memo.md (Q2 table, Q4 native throughput)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
    buckets = ["short\n(35-604)", "mid\n(2.1-2.7k)", "long\n(8.3-8.8k)", "very long\n(12-16k)"]
    er = {"sparse draft": [7.99, 6.83, 7.17, 7.34], "4-bit draft": [7.38, 7.60, 7.45, 7.61],
          "4-bit + sparse": [6.91, 6.38, 6.46, 6.76]}
    cols = [C_SPARSE, C_AUX, C_W4]
    x = np.arange(4)
    for i, (k, v) in enumerate(er.items()):
        bars = a.bar(x + (i - 1) * 0.27, v, 0.27, label=k, color=cols[i])
        label_bars(a, bars, "{:.1f}", 0.05, 6.5)
    a.axhline(9, color="k", lw=0.8, ls=":")
    a.text(3.45, 9.05, "max 9", ha="right", va="bottom", fontsize=7)
    a.set_xticks(x, buckets)
    a.set_ylim(0, 11.6)
    a.set_ylabel("tokens per round, E[R]")
    a.set_xlabel("context length at the round (tokens)")
    a.set_title("(a) Acceptance (1.7B, k = 8)")
    a.legend(ncol=3, loc="upper center", frameon=False, columnspacing=1.0, handlelength=1.2)

    names = ["eager\ngreedy", "eager\nsampl.", "graph\ngreedy\nA", "graph\ngreedy\nB", "graph\nsampl."]
    ratio = [0.665, 0.660, 0.673, 0.610, 0.868]
    bars = b.bar(names, ratio, color=C_SPARSE, width=0.6)
    label_bars(b, bars)
    b.axhline(1, color="k", lw=0.8, ls="--")
    b.text(4.4, 1.01, "break-even", ha="right", va="bottom", fontsize=7.5)
    b.set_ylim(0, 1.15)
    b.set_ylabel("sparse / normal throughput")
    b.set_title("(b) Upstream speed")
    b.tick_params(axis="x", labelsize=7.5)
    save(fig, "fig_phase1")


# ---------------------------------------------------------------- synthetic grid
def fig_grid():
    # results/P2/native_scaling_512k_m70_audit_final/speedup.csv
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results/P2/native_scaling_512k_m70_audit_final/speedup.csv"))))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    cmap = {8: "#9ecae1", 16: "#4292c6", 32: "#08519c", 64: "#08306b"}
    for B in (8, 16, 32, 64):
        pts = sorted((int(r["context"]), float(r["measured_speedup"])) for r in rows
                     if int(r["batch"]) == B and r["k"] == "8" and r["scheduler"] == "naive")
        a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=cmap[B], label=f"batch {B}")
    a.axhline(1, color="k", lw=0.8, ls="--")
    a.set_xscale("log", base=2)
    a.set_xticks([2048, 4096, 8192, 16384], ["2k", "4k", "8k", "16k"])
    a.set_xlabel("context length per request (tokens)")
    a.set_ylabel("sparse / normal throughput")
    a.set_title("(a) Measured (E[R] about 8.7)")
    a.legend(frameon=False, loc="lower right", fontsize=7.5)
    a.set_ylim(0.8, 2.15)

    for B in (8, 16, 32, 64):
        pts = sorted((int(r["context"]), float(r["scenario_S_R6p5"])) for r in rows
                     if int(r["batch"]) == B and r["k"] == "8" and r["scheduler"] == "naive")
        b.plot([p[0] for p in pts], [p[1] for p in pts], "s--", color=cmap[B], label=f"batch {B}")
    b.axhline(1, color="k", lw=0.8, ls="--")
    b.set_xscale("log", base=2)
    b.set_xticks([2048, 4096, 8192, 16384], ["2k", "4k", "8k", "16k"])
    b.set_xlabel("context length per request (tokens)")
    b.set_title("(b) Same costs at E[R] = 6.5")
    b.set_ylim(0.8, 2.15)
    save(fig, "fig_grid")


# ---------------------------------------------------------------- Marlin microbench
def fig_marlin():
    # coord/reviews/P2_marlin_l0_codex.md
    rows = [8, 64, 128, 256, 640]
    warm = [1.931, 1.088, 0.864, 0.759, 0.875]
    cold = [1.827, 1.155, 0.923, 0.785, 0.874]
    fig, a = plt.subplots(figsize=(3.6, 2.7))
    a.plot(rows, warm, "o-", color=C_W4, label="graph, warm cache")
    a.plot(rows, cold, "s--", color="#fdae6b", label="graph, cache pressure")
    a.axhline(1, color="k", lw=0.8, ls="--")
    a.axvspan(8, 32, color="#fee6ce", alpha=0.6, lw=0)
    a.text(16, 0.72, "draft step:\nrows = batch", ha="center", fontsize=7.5)
    a.set_xscale("log", base=2)
    a.set_xticks(rows, [str(r) for r in rows])
    a.set_xlabel("rows per matrix product (tokens in the call)")
    a.set_ylabel("16-bit time / 4-bit time")
    a.set_title("4-bit kernel wins only for few rows")
    a.legend(frameon=False)
    save(fig, "fig_marlin")


# ---------------------------------------------------------------- aligned synthetic
def fig_aligned():
    # coord/reviews/P2_aligned_{full,b16,b32,8b_v4_b8,8b_v4_b16}_codex.md
    cells = ["b8\n2k", "b8\n8k", "b16\n2k", "b16\n8k", "b32\n2k", "b32\n4k"]
    sp = [1.081, 1.508, 1.233, 1.964, 1.400, 1.847]
    w4 = [1.337, 1.805, 1.480, 2.255, 1.580, 2.046]
    cells8 = ["b8\n2k", "b8\n4k", "b16\n2k"]
    sp8 = [0.983, 1.031, 0.992]
    w48 = [1.514, 1.496, 1.454]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [2, 1]}, sharey=True)
    for ax, c, s, w, t in ((a, cells, sp, w4, "(a) Qwen3-1.7B, k = 8"), (b, cells8, sp8, w48, "(b) Qwen3-8B, k = 4")):
        x = np.arange(len(c))
        label_bars(ax, ax.bar(x - 0.2, s, 0.4, color=C_SPARSE, label="sparse draft"), size=7)
        label_bars(ax, ax.bar(x + 0.2, w, 0.4, color=C_W4, label="4-bit + sparse draft"), size=7)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_xticks(x, c)
        ax.set_title(t)
        ax.set_xlabel("batch size / context length")
    a.set_ylabel("throughput / normal decoding")
    a.set_ylim(0, 2.55)
    a.legend(frameon=False, loc="upper left")
    save(fig, "fig_aligned")


# ---------------------------------------------------------------- real prompts
def fig_real():
    # BOARD.md 05:56Z/06:55Z; P2_real_8b_cap4096_codex.md; P2_real_8b_cap4096_repeats_codex.md
    fig, a = plt.subplots(figsize=(7.2, 2.9))
    groups = ["1.7B, batch 8\n(cap 16k, 1 run)", "1.7B, batch 16\n(cap 16k, 1 run)",
              "8B, batch 8\n(cap 4k, 2 runs)", "8B, batch 16\n(cap 4k, 2 runs)"]
    sp = [[0.843], [0.952], [0.876, 0.870], [0.893, 0.889]]
    w4 = [[0.872], [0.956], [1.232, 1.230], [1.191, 1.179]]
    x = np.arange(4)
    for i in range(4):
        for vals, off, col in ((sp[i], -0.2, C_SPARSE), (w4[i], 0.2, C_W4)):
            m = float(np.mean(vals))
            a.bar(x[i] + off, m, 0.4, color=col)
            a.plot([x[i] + off] * len(vals), vals, "k_", ms=9, mew=1.2)
            a.text(x[i] + off, max(vals) + 0.015, f"{m:.2f}", ha="center", fontsize=8)
    a.bar(0, 0, color=C_SPARSE, label="sparse draft (16-bit weights)")
    a.bar(0, 0, color=C_W4, label="4-bit + sparse draft")
    a.axhline(1, color="k", lw=0.8, ls="--")
    
    a.set_xticks(x, groups)
    a.set_ylim(0, 1.55)
    a.set_ylabel("throughput / normal decoding")
    a.set_title("Real math prompts, sampling at T = 0.6")
    a.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "fig_real")


def fig_real_breakdown():
    # P2_real_b8_speed_codex.md (1.7B) ; P2_real_8b_cap4096_repeats_codex.md (8B phase means, timing r1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1, 1.3]})
    bk = ["<2k", "2-4k", "4-8k", "8-16k"]
    r = [0.707, 0.747, 0.856, 1.012]
    bars = a.bar(bk, r, color=C_SPARSE, width=0.6)
    label_bars(a, bars)
    a.axhline(1, color="k", lw=0.8, ls="--")
    a.set_ylim(0, 1.15)
    a.set_xlabel("median context in the batch (tokens)")
    a.set_ylabel("sparse / normal throughput")
    a.set_title("(a) 1.7B, batch 8")

    # cycle cost in ms: equal expected output = E[R] normal steps
    full_step = 17.7333
    arms = [("normal\n(4.37 steps)", [4.3699 * full_step, 0, 0], C_FULL),
            ("sparse draft\n(16-bit)", [4 * 16.5478, 21.3182, 2.7352], C_SPARSE),
            ("4-bit + sparse\ndraft", [4 * 9.6444, 21.3480, 2.8090], C_W4)]
    for i, (n, parts, col) in enumerate(arms):
        bot = 0
        for j, (p, alpha) in enumerate(zip(parts, (1.0, 0.6, 0.3))):
            if p > 0:
                b.bar(i, p, 0.55, bottom=bot, color=col, alpha=alpha, edgecolor="white")
                lab = ["4 drafts", "verify", "stall"][j] if i > 0 else "normal"
                if p > 6:
                    b.text(i, bot + p / 2, f"{lab}\n{p:.1f}", ha="center", va="center", fontsize=7.5,
                           color="white" if alpha == 1.0 else "black")
                bot += p
        b.text(i, bot + 1.5, f"{bot:.1f} ms", ha="center", fontsize=8.5, fontweight="bold")
    b.set_xticks(range(3), [x[0] for x in arms])
    b.set_ylim(0, 106)
    b.set_ylabel("time per round (ms)")
    b.set_title("(b) 8B, batch 8: cost of one round")
    save(fig, "fig_real_breakdown")


def fig_quality():
    # P2_real_8b_cap4096_*_codex.md ; BOARD.md ; P2_real_1p7b_b16_cohort_codex.md ; P2_phase1_matched_quality_codex.md
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.7, 1]})
    runs = ["1.7B\nb8", "1.7B\nb16", "8B b8\nrun 1", "8B b8\nrun 2", "8B b8\ninstr.", "8B b16\nrun 1", "8B b16\nrun 2"]
    full = [45, 41, 24, 24, 24, 21, 21]
    sp = [42, 44, 20, 23, 22, 21, 21]
    w4 = [43, 41, 23, 22, 23, 20, 20]
    x = np.arange(len(runs))
    for v, off, col, lab in ((full, -0.27, C_FULL, "normal decoding"), (sp, 0, C_SPARSE, "sparse draft"),
                             (w4, 0.27, C_W4, "4-bit + sparse draft")):
        label_bars(a, a.bar(x + off, v, 0.27, color=col, label=lab), "{:.0f}", 0.5, 6)
    a.set_xticks(x, runs)
    a.tick_params(axis="x", labelsize=7.5)
    a.set_ylim(0, 60)
    a.set_ylabel("correct out of 60")
    a.set_title("(a) Graded accuracy per run")
    a.legend(frameon=False, ncol=1, loc="upper right", fontsize=7.5)

    arms = ["vLLM\n16-bit", "vLLM\n4-bit\ntarget", "normal", "sparse\ndraft", "4-bit+\nsparse\ndraft"]
    corr = [20, 17, 23, 22, 22]
    trunc = [8, 11, 3, 4, 6]
    cols = ["#bdbdbd", "#fdae6b", C_FULL, C_SPARSE, C_W4]
    xb = np.arange(5)
    label_bars(b, b.bar(xb, corr, 0.6, color=cols), "{:.0f}", 0.3, 7.5)
    b.plot(xb, trunc, "kx", ms=6, label="truncated at cap")
    b.set_xticks(xb, arms)
    b.tick_params(axis="x", labelsize=7.5)
    b.set_ylim(0, 30)
    b.set_ylabel("correct out of 30")
    b.set_title("(b) 1.7B, same 30 prompts")
    b.legend(frameon=False, fontsize=7.5)
    save(fig, "fig_quality")


# ---------------------------------------------------------------- correctness
def fig_gates():
    # P2_gate2_v1_1p7b_smoke_codex.md
    fig, a = plt.subplots(figsize=(3.7, 2.7))
    arms = ["normal\ndecoding", "sparse\ndraft", "4-bit +\nsparse"]
    fails = [229 / 4096, 234 / 4062, 235 / 4127]
    bars = a.bar(arms, [100 * f for f in fails], color=[C_FULL, C_SPARSE, C_W4], width=0.55)
    for bb, t in zip(bars, ["229/4096", "234/4062", "235/4127"]):
        a.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.1, t, ha="center", fontsize=8)
    a.axhline(0, color="k", lw=0.8)
    a.set_ylim(0, 7.2)
    a.set_ylabel("tokens failing the gate (%)")
    a.set_title("Same-engine reference test (1.7B):\nall arms fail equally")
    save(fig, "fig_gates")


def fig_kv_layers():
    # P2_pillar_verify_r3_codex.md per-layer table (two probes, fix1 vs fix2 scenes)
    c49 = [0, 18139, 58726, 70267, 72922, 76106, 78662, 80408, 82493, 83578, 83510, 82701, 84010, 83803, 85596,
           86545, 86027, 86229, 85897, 85127, 85182, 86022, 85866, 86608, 86853, 88086, 88092, 88722]
    m49 = [0, .5, 1, .5, .5, .5, .5, .5, .28125, .421875, .625, .2734375, .75, .5, .5, .75, .3125, .40625, .625,
           .75, .875, 1, 1.5, 1.75, 2.75, 4.625, 4.5, 6]
    c220 = [177, 215060, 303750, 338785, 346694, 359747, 370815, 380687, 388309, 391179, 392941, 390699, 397737,
            396850, 402706, 403748, 401154, 400313, 395686, 394384, 395400, 395442, 393184, 393052, 393485, 396919,
            398615, 398734]
    m220 = [1, 1, 1, 1, 1, 1, .65625, .75, .69921875, .6875, 1.25, .53125, .75, 1.125, 2.25, 1.2717285, 1.234375,
            2.5, 1.9472656, 2.34375, 3.3398438, 3.75, 4.109375, 4.5, 5.125, 5.625, 6.5, 6.921875]
    tot49, tot220 = 49 * 2 * 8 * 128, 220 * 2 * 8 * 128
    L = np.arange(28)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7))
    a.plot(L, [100 * c / tot49 for c in c49], "o-", ms=3, color=C_SPARSE, label="49-token prompt")
    a.plot(L, [100 * c / tot220 for c in c220], "s-", ms=3, color=C_W4, label="220-token prompt")
    a.set_xlabel("transformer layer")
    a.set_ylabel("cached values that differ (%)")
    a.set_ylim(0, 100)
    a.set_title("(a) Share of the prompt's cache that changed")
    a.legend(frameon=False)
    b.plot(L, m49, "o-", ms=3, color=C_SPARSE)
    b.plot(L, m220, "s-", ms=3, color=C_W4)
    b.set_xlabel("transformer layer")
    b.set_ylabel("largest absolute difference")
    b.set_title("(b) Size of the largest change")
    save(fig, "fig_kv_layers")


def fig_amplification():
    # analytic: two surviving tokens, temperature T; p = 1/(1+exp(-gap/T)); logits quantised in 0.25 steps
    T = 0.6
    g = np.linspace(-1.5, 3.2, 400)
    p = 1 / (1 + np.exp(-g / T))
    fig, a = plt.subplots(figsize=(4.6, 3.1))
    a.plot(g, p, color="k", lw=1.2)
    grid = np.arange(-1.5, 3.25, 0.25)
    a.plot(grid, 1 / (1 + np.exp(-grid / T)), "o", ms=3, color="#9e9e9e", label="reachable gaps (0.25 steps)")

    def arrow(g0, g1, col, txt, dy):
        p0, p1 = 1 / (1 + np.exp(-g0 / T)), 1 / (1 + np.exp(-g1 / T))
        a.annotate("", xy=(g1, p1), xytext=(g0, p0), arrowprops=dict(arrowstyle="->", color=col, lw=1.8))
        a.text((g0 + g1) / 2 + 0.12, (p0 + p1) / 2 + dy, txt, color=col, fontsize=7.5)

    arrow(0.25, 0.5, C_SPARSE, "", 0)
    arrow(0.75, 1.0, C_AUX, "", 0)
    arrow(0.25, -0.25, C_W4, "", 0)
    a.text(0.62, 0.60, "0.25 to 0.50:\nshift 0.094", color=C_SPARSE, fontsize=7, va="center")
    a.text(1.08, 0.78, "0.75 to 1.00: shift 0.064", color=C_AUX, fontsize=7, va="center")
    a.text(-1.45, 0.60, "+0.25 to -0.25\n(order flips):\nshift 0.205", color=C_W4, fontsize=7, va="center")
    a.axvspan(1.75, 3.2, color="#eeeeee", lw=0)
    a.text(2.48, 0.25, "gap 1.75 to 2.0:\nrunner-up leaves\nthe top-p set,\njump 0.051", ha="center", fontsize=7)
    a.set_xlabel("logit gap between the two leading tokens")
    a.set_ylabel("probability of the leading token")
    a.set_title("Effect of one 0.25 logit step (T = 0.6)")
    a.set_xlim(-1.5, 3.2)
    a.legend(frameon=False, loc="lower right", fontsize=7, bbox_to_anchor=(0.72, 0.0))
    save(fig, "fig_amplification")


def fig_held():
    # P2_path_conditioned_1p7b_codex.md, P2_path_v2_1p7b_incomplete_codex.md, P2_path_v3_8b_codex.md
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    cfg = ["1.7B\n16-bit\ndraft", "1.7B\n4-bit\ndraft", "8B\n16-bit\ndraft", "8B\n4-bit\ndraft"]
    matched = [(26712, 26712), (26496, 26496), (15640, 15640), (15760, 15760)]
    single = [(23608, 26712), (23316, 26496), (13750, 15640), (13732, 15760)]
    x = np.arange(4)
    bm = a.bar(x - 0.2, [100 * n / d for n, d in matched], 0.4, color=C_AUX, label="vs normal, same call shape")
    bs = a.bar(x + 0.2, [100 * n / d for n, d in single], 0.4, color="#9467bd", label="vs normal, one token per call")
    for bb, (n, d) in zip(bm, matched):
        a.text(bb.get_x() + bb.get_width() / 2, 50, f"{n:,} / {d:,}", ha="center", va="center", rotation=90, fontsize=7.5, color="white")
    for bb, (n, d) in zip(bs, single):
        a.text(bb.get_x() + bb.get_width() / 2, 50, f"{n:,} / {d:,}", ha="center", va="center", rotation=90, fontsize=7.5, color="white")
        a.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{100 * n / d:.1f}%", ha="center", fontsize=7)
    a.set_xticks(x, cfg)
    a.set_ylim(0, 128)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_ylabel("rows bit-identical (%)")
    a.set_title("(a) Verification pass compared with...")
    a.legend(frameon=False, loc="upper center", fontsize=7.5)

    # distribution of non-zero TV in the first 1.7B run (14,400 rows per arm), audit rows JSONL
    for arm, col, lab in (("bf16", C_SPARSE, "16-bit draft"), ("w4", C_W4, "4-bit draft")):
        tv = []
        with open(os.path.join(ROOT, f"coord/reviews/P2_path_conditioned_1p7b_{arm}_codex_rows.jsonl")) as fh:
            for line in fh:
                d = json.loads(line)
                if not d["p_equal"]:
                    tv.append(d["TV"])
        b.hist(tv, bins=np.linspace(0, 0.21, 43), histtype="step", color=col, lw=1.3, label=f"{lab}")
    for v, t in ((0.0513, "0.051"), (0.1027, "0.103"), (0.2054, "0.205")):
        b.axvline(v, color="k", lw=0.6, ls=":")
        b.text(v, 0.985, t, transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=7,
               bbox=dict(fc="white", ec="none", pad=0.5))
    b.set_yscale("log")
    b.set_xlabel("total variation (rows that differ)")
    b.set_ylabel("rows")
    b.set_title("(b) 1.7B, one token per call")
    b.set_ylim(0.8, 900)
    b.legend(frameon=False, fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.6))
    save(fig, "fig_held")


def fig_timeline():
    # coord/BOARD.md timestamps (UTC), 2026-11-23 20:45 to 2026-11-24 20:15; spans approximate
    ev = [
        (0.0, 2.5, "8B quantisation and 4-bit kernel test", C_AUX),
        (2.0, 3.0, "synthetic speed runs (up to 2.25x)", C_W4),
        (3.8, 3.5, "real-prompt runner, upstream crash fixed", C_FULL),
        (7.3, 3.0, "1.7B real prompts: below 1x, profiled", C_SPARSE),
        (10.0, 4.5, "8B real prompts: 1.23x, then repeated", C_W4),
        (11.5, 6.7, "job-queue crash loop (361 failed starts)", "#d62728"),
        (18.3, 1.8, "probability shift localised", "#9467bd"),
        (19.6, 0.9, "same-engine reference test: FAIL", "#d62728"),
        (20.0, 3.6, "held-state comparison, 1.7B then 8B", C_AUX),
    ]
    fig, a = plt.subplots(figsize=(7.4, 2.9))
    n = len(ev)
    for i, (t0, dur, lab, col) in enumerate(ev):
        y = n - 1 - i
        a.barh(y, dur, left=t0, height=0.62, color=col)
        if t0 + dur < 13:
            a.text(t0 + dur + 0.25, y, lab, ha="left", va="center", fontsize=8)
        else:
            a.text(t0 - 0.25, y, lab, ha="right", va="center", fontsize=8)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlim(0, 24)
    a.set_xticks(range(0, 25, 4), ["20:45", "00:45", "04:45", "08:45", "12:45", "16:45", "20:45"])
    a.set_xlabel("UTC, 23 November 20:45 to 24 November 20:45")
    save(fig, "fig_timeline")


if __name__ == "__main__":
    for f in (fig_phase1, fig_grid, fig_marlin, fig_aligned, fig_real, fig_real_breakdown, fig_quality,
              fig_gates, fig_kv_layers, fig_amplification, fig_held, fig_timeline):
        f()
        print("ok", f.__name__)
