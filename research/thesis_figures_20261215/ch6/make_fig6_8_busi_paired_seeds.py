#!/usr/bin/env python3
"""BUSI matched-seed comparison of ImageNet vs FractalDB-1k initialization (validation split, Hakusan A100, seeds 42/3407/2026).
Reads data/ch6_results.json (read-only Hakusan harvest). Lines join identical seeds; horizontal bar = mean; SD = sample SD (n-1)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
B = json.load(open(HERE / "data" / "ch6_results.json"))["busi"]["val"]
SEEDS = ["42", "3407", "2026"]
MARK = {"42": "o", "3407": "s", "2026": "^"}
COL = {"imagenet": "#0072B2", "fractaldb1k": "#009E73"}
assert all(s in B[c] for c in COL for s in SEEDS), "BUSI needs all 3 seeds for both initializations"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
PANELS = [("(a) Validation Dice (%) ↑", "val_dice", 100.0, "Validation Dice (%)", "{:+.2f} pp", True),
          ("(b) Validation HD95 (pixels) ↓", "val_hd95_px", 1.0, "Validation HD95 (pixels)", "{:+.2f} px", False)]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.1), gridspec_kw={"wspace": 0.38})
for ax, (title, key, sc, ylab, dfmt, higher) in zip(axes, PANELS):
    v = {c: {s: B[c][s][key] * sc for s in SEEDS} for c in COL}
    allv = [x for c in v for x in v[c].values()]
    lo, hi = min(allv), max(allv); span = hi - lo
    for s in SEEDS:
        a, b = v["imagenet"][s], v["fractaldb1k"][s]
        better = (b > a) if higher else (b < a)
        ax.plot([0, 1], [a, b], color="#2b2b2b" if better else "#c0504d", lw=1.2, ls="-" if better else "--", alpha=0.8, zorder=1)
        for x, c, y in ((0, "imagenet", a), (1, "fractaldb1k", b)):
            ax.scatter(x, y, marker=MARK[s], s=48, color=COL[c], edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(f"Seed {s}: {dfmt.format(b - a)}", xy=(0, a), xytext=(-9, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7.8, color="#333333")
    means, sds = {}, {}
    for x, c in ((0, "imagenet"), (1, "fractaldb1k")):
        arr = np.array(list(v[c].values())); means[c] = arr.mean(); sds[c] = arr.std(ddof=1)
        ax.hlines(means[c], x - 0.22, x + 0.22, color=COL[c], lw=3.2, zorder=2)
    ax.set_xlim(-1.75, 1.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"ImageNet\nmean {means['imagenet']:.2f}\n(SD {sds['imagenet']:.2f})", f"FractalDB-1k\nmean {means['fractaldb1k']:.2f}\n(SD {sds['fractaldb1k']:.2f})"], fontsize=8.3)
    ax.set_ylim(lo - 0.12 * span, hi + 0.12 * span)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#dcdcdc", lw=0.6); ax.set_axisbelow(True)
handles = [Line2D([], [], marker=MARK[s], ls="", color="#555555", markersize=6, label=f"Seed {s}") for s in SEEDS] + \
          [Line2D([], [], color="#555555", lw=3.2, label="Horizontal bar = Mean"),
           Line2D([], [], color="#2b2b2b", lw=1.2, label="FractalDB-1k better"),
           Line2D([], [], color="#c0504d", lw=1.2, ls="--", label="ImageNet better")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 1.0), columnspacing=1.3, handlelength=1.6)
fig.subplots_adjust(left=0.09, right=0.985, top=0.79, bottom=0.2)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig6_8_busi_paired_seeds.{ext}", dpi=300, facecolor="white")
print("saved")
