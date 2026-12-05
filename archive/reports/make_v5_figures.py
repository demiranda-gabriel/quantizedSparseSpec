"""Phase 3 figures for results_report.tex version 5.
Run: uv run --no-project --with matplotlib --with numpy python make_v5_figures.py
Sources: results/P5_astra/p5_report.json (92 timing rows), gate_review_arithmetic.json,
headline_gate_sensitivity.json.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P5 = os.path.abspath(os.path.join(HERE, "..", "results_summary", "p5_20261127"))
P6 = os.path.abspath(os.path.join(HERE, "..", "results_summary", "p6_20261128"))
OUT = os.path.join(HERE, "figures")
C_Q, C_BOTH, C_BOTH4, C_OFF, C_SMALL = "#2ca02c", "#e6550d", "#fdae6b", "#7f7f7f", "#6a51a3"
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 7.6,
    "xtick.labelsize": 8.3, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "figure.constrained_layout.use": True,
})

ROWS = {r["run"]: r for r in json.load(open(os.path.join(P5, "p5_report.json")))["rows"]}


def rr(run, key="all_slot_ratio_to_base"):
    return ROWS[run][key]


# cell label -> {series: [runs]}
CELLS = [
    ("batch 32\ncap 1,024", {"q": ["short_b32_c1024_r1_fullk6", "short_b32_c1024_r2_fullk6"],
                              "b4": ["short_b32_c1024_r1_s20k4", "short_b32_c1024_r2_s20k4"],
                              "b6": ["short_b32_c1024_r1_s20k6", "short_b32_c1024_r2_s20k6"]}),
    ("batch 16\ncap 1,024", {"q": ["short_b16_c1024_r1_fullk6", "short_b16_c1024_r2_fullk6"],
                              "b4": ["short_b16_c1024_r1_s20k4", "short_b16_c1024_r2_s20k4"],
                              "b6": ["short_b16_c1024_r1_s20k6", "short_b16_c1024_r2_s20k6"]}),
    ("batch 16\ncap 4,096", {"q": ["head_b16_c4096_r1_fullk6", "head_b16_c4096_r2_fullk6"],
                              "b4": ["head_b16_c4096_r1_s20k4", "head_b16_c4096_r2_s20k4"],
                              "b6": ["head_b16_c4096_r1_s20k6", "head_b16_c4096_r2_s20k6"]}),
    ("batch 8\ncap 4,096", {"q": ["head_b8_c4096_r1_fullk6", "head_b8_c4096_r2_fullk6"],
                             "b4": ["head_b8_c4096_r1_s20k4", "head_b8_c4096_r2_s20k4"],
                             "b6": ["head_b8_c4096_r1_s20k6", "head_b8_c4096_r2_s20k6"]}),
    ("batch 8\ncap 8,192", {"q": ["head_b8_c8192_r1_fullk6", "head_b8_c8192_r2_fullk6"],
                             "b4": ["head_b8_c8192_r1_s20k4", "head_b8_c8192_r2_s20k4"],
                             "b6": ["head_b8_c8192_r1_s20k6", "head_b8_c8192_r2_s20k6"]}),
    ("batch 4\ncap 16,384", {"q": ["cap16384_b4_w4_full_r1", "cap16384_b4_w4_full_r2"],  # draft length 4
                              "b4": ["s4_large_k4_t", "head_b4_c16384_r2_s20k4"],
                              "b6": ["s4_large_k6_t", "head_b4_c16384_r2_s20k6"]}),
]
SER = (("q", "4-bit weights alone, draft length 6", C_Q),
       ("b4", "4-bit + sparse 20%, draft length 4", C_BOTH4),
       ("b6", "4-bit + sparse 20%, draft length 6", C_BOTH))


def cell_means(key="all_slot_ratio_to_base"):
    return [{s: float(np.mean([rr(x, key) for x in runs])) for s, runs in d.items()} for _, d in CELLS]


def fig_regime():
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.75), gridspec_kw={"width_ratios": [2.7, 2.5, 1.3]})
    dump = {}
    # (a) long answers, P5 benchmark with the batch kept full
    ax = axs[0]
    cells = CELLS[2:]
    x = np.arange(len(cells))
    w = 0.27
    for j, (lab, d) in enumerate(cells):
        means = {s: float(np.mean([rr(r) for r in d[s]])) for s in d}
        best = max(means, key=means.get)
        for i, (s, name, col) in enumerate(SER):
            xx = x[j] + (i - 1) * w
            vals = [rr(r) for r in d[s]]
            dump[f"{lab}|{s}".replace("\n", " ")] = round(means[s], 3)
            ax.bar(xx, means[s], w, color=col, edgecolor="white", linewidth=0.4, label=name if j == 0 else None)
            ax.plot([xx] * len(vals), vals, "k_", ms=6, mew=1.0)
            ax.text(xx, max(vals) + 0.015, f"{means[s]:.2f}", ha="center", fontsize=5.3,
                    fontweight="bold" if s == best else "normal")
    ax.text(x[-1] - w, 0.08, "length 4", rotation=90, ha="center", va="bottom", fontsize=6.5, color="white")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, [c[0] for c in cells], fontsize=7.4)
    ax.set_ylim(0, 1.95)
    ax.set_ylabel("tokens per second / no speculation")
    ax.set_title("(a) long answers, batch kept full")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # (b) short answers by number of active requests, adaptive engine calibration (two runs pooled)
    ax = axs[1]
    lev = json.load(open(os.path.join(P6, "e3_table.json")))["levels"]
    loads = ["4", "8", "16", "32"]
    x = np.arange(len(loads))
    for i, (s, col) in enumerate((("full:6", C_Q), ("sparse:4", C_BOTH4), ("sparse:6", C_BOTH))):
        vals = [lev[l]["scores"][s] / lev[l]["scores"]["off"] for l in loads]
        dump["cal|" + s] = [round(v, 3) for v in vals]
        ax.bar(x + (i - 1) * w, vals, w, color=col, edgecolor="white", linewidth=0.4)
        for xx, v, l in zip(x + (i - 1) * w, vals, loads):
            best = max(lev[l]["scores"], key=lev[l]["scores"].get) == s
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.3, fontweight="bold" if best else "normal")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, loads)
    ax.set_ylim(0, 1.95)
    ax.set_yticklabels([])
    ax.set_xlabel("active requests")
    ax.set_title("(b) short answers, by load")

    ax = axs[2]
    big = {2: ["s4_large_k2_t"], 4: ["s4_large_k4_t", "head_b4_c16384_r2_s20k4"], 5: ["head_b4_c16384_optional_s20k5"],
           6: ["s4_large_k6_t", "head_b4_c16384_r2_s20k6"], 7: ["head_b4_c16384_optional_s20k7"]}
    small = {2: ["small_ext_b8_s05_k2"], 3: ["small_ext_b8_s05_k3", "small_ext_repeat_small_ext_b8_s05_k3"],
             4: ["s4_small_k4_t"], 6: ["small_ext_b8_s05_k6"], 8: ["s4_small_k8_t"]}
    for d, col, lab in ((big, C_BOTH, "Qwen3-8B, batch 4"), (small, C_SMALL, "Qwen3-1.7B, batch 8")):
        ks = sorted(d)
        ax.plot(ks, [np.mean([rr(r) for r in d[k]]) for k in ks], ls="-", marker="o", ms=3.6, lw=1.3, color=col, label=lab)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks([2, 3, 4, 5, 6, 7, 8])
    ax.set_ylim(0.85, 1.6)
    ax.set_xlabel("draft length")
    ax.set_title("(c) draft length")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.6, borderaxespad=0.1)
    fig.savefig(os.path.join(OUT, "res_regime.pdf"))
    plt.close(fig)
    return dump


def fig_headroom():
    g = json.load(open(os.path.join(P5, "gate_review_arithmetic.json")))["timing"]
    h = json.load(open(os.path.join(P5, "headline_gate_sensitivity.json")))
    e3 = json.load(open(os.path.join(P6, "e3_gate.json")))["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.75), gridspec_kw={"width_ratios": [1.45, 1.4, 1.6]})
    dump = {}
    ax = axs[0]
    labs = ["<0.5k", "0.5-1k", "1-2k", "2-4k", "4-6k", "6-8k", "8-12k", ">12k"]
    for arm, name, col, ls, mk in (("full4", "4-bit alone, length 4", C_Q, "-", "s"),
                                   ("s05k4", "4-bit + sparse 5%, length 4", C_BOTH4, "--", "v"),
                                   ("s20k4", "4-bit + sparse 20%, length 4", C_BOTH4, "-", "o"),
                                   ("s20k6", "4-bit + sparse 20%, length 6", C_BOTH, "-", "o")):
        r = g["bins"][arm]["rates"]
        pts = [(i, v) for i, v in enumerate(r) if v is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk, ms=3.6, lw=1.3, color=col, label=name)
    ax.set_xticks(range(8), labs, rotation=40, ha="right", fontsize=7.2)
    ax.set_xlabel("context length (median of the batch)")
    ax.set_ylabel("tokens per second in decoding rounds")
    ax.set_ylim(240, 420)
    ax.set_title("(a) speed against context, batch 4")
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", handlelength=2.0, borderaxespad=0.0)

    # (b) changing-load traces: throughput relative to speculation off
    ax = axs[1]
    arms = (("full:6", "4-bit alone, length 6", C_Q), ("sparse:6", "4-bit + sparse 20%, length 6", C_BOTH),
            ("table", "controller", "#3182bd"))
    w = 0.27
    for j, tr in enumerate(("eval_a", "eval_b")):
        rows = [r for r in e3 if r["trace"] == tr]
        for i, (a, name, col) in enumerate(arms):
            vals = [(r["table_tps"] if a == "table" else r["fixed_tps"][a]) / r["fixed_tps"]["off"] for r in rows]
            xx = j + (i - 1) * w
            dump[f"e3|{tr}|{a}"] = [round(v, 4) for v in vals]
            ax.bar(xx, np.mean(vals), w, color=col, edgecolor="white", linewidth=0.4, label=name if j == 0 else None)
            ax.plot([xx] * len(vals), vals, "k_", ms=6, mew=1.0)
            ax.text(xx, max(vals) + 0.006, f"{np.mean(vals):.3f}", ha="center", fontsize=6.0)
    ax.set_xticks([0, 1], ["load 4-8-16-32", "load 32-4-16-8-32"], fontsize=7.2)
    ax.set_ylim(1.0, 1.42)
    ax.set_ylabel("tokens per second / no speculation")
    ax.set_title("(b) changing load")
    ax.legend(frameon=False, fontsize=6.4, loc="upper left", handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)

    # (c) gain over the best fixed setting
    ax = axs[2]
    groups = []
    for lab, runs in (("B16\n4,096", ["head_b16_c4096_r1", "head_b16_c4096_r2"]), ("B8\n4,096", ["head_b8_c4096_r1", "head_b8_c4096_r2"]),
                      ("B8\n8,192", ["head_b8_c8192_r1", "head_b8_c8192_r2"])):
        groups.append((lab, [h[r]["scored_spread1"]["increment_percent"] for r in runs], "#9ecae1"))
    groups.append(("B4\n16,384", [g["scenarios"]["all_four_scored_spread0"]["increment_percent"]], "#9ecae1"))
    groups.append(("ideal", [100 * r["oracle_headroom_H"] for r in e3], "#bdbdbd"))
    groups.append(("real", [100 * r["G"] for r in e3], "#3182bd"))
    for j, (lab, vals, col) in enumerate(groups):
        n = len(vals)
        dump["gain|" + lab.replace("\n", " ")] = [round(v, 2) for v in vals]
        for q, v in enumerate(vals):
            ax.bar(j + (q - (n - 1) / 2) * (0.8 / max(n, 2)), v, 0.8 / max(n, 2) * 0.92, color=col)
    ax.axvline(3.5, color="k", lw=0.5, ls=":")
    ax.text(1.5, 6.9, "inside a request\n(hindsight)", ha="center", va="top", fontsize=6.6)
    ax.text(4.5, 6.9, "changing load\n(4 runs)", ha="center", va="top", fontsize=6.6)
    ax.axhline(5, color="crimson", lw=0.9, ls="--")
    ax.text(5.45, 5.08, "5% gate", color="crimson", fontsize=7, ha="right", va="bottom")
    ax.set_xticks(range(len(groups)), [gp[0] for gp in groups], fontsize=6.6)
    ax.set_ylim(0, 7)
    ax.set_ylabel("gain over best fixed setting (%)")
    ax.set_title("(c) what adapting gains")
    fig.savefig(os.path.join(OUT, "res_headroom.pdf"))
    plt.close(fig)
    return dump


def mix(dump):
    """Predicted throughput on a mixed workload: equal base-model time in each listed cell."""
    means = cell_means()
    out = {}
    for name, idx in (("B32/1k + B16/4k + B4/16k", [0, 2, 5]), ("B32/1k + B8/8k", [0, 4]), ("all six", list(range(6)))):
        res = {}
        for pol in ("off", "q", "b6", "table"):
            t = 0.0
            for i in idx:
                m = means[i]
                r = {"off": 1.0, "q": m["q"], "b6": m["b6"], "table": max(1.0, max(m.values()))}[pol]
                t += 1.0 / r
            res[pol] = round(len(idx) / t, 3)
        res["table_over_best_fixed_percent"] = round(100 * (res["table"] / max(res["off"], res["q"], res["b6"]) - 1), 1)
        out[name] = res
    return out


if __name__ == "__main__":
    d = {"regime": fig_regime(), "headroom": fig_headroom()}
    json.dump(d, open(os.path.join(OUT, "v5_numbers.json"), "w"), indent=1)
    print(json.dumps(d, indent=1))
