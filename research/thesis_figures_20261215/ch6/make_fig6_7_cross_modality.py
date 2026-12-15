#!/usr/bin/env python3
"""Figure 6.7 (cross-modality comparison of initialization strategies), final layout (t173u checklist).
Reads data/ch6_results.json (same-A100 validation Dice from the read-only Hakusan harvest).
Panels: (a) Synapse CT, (b) ACDC 100%, (c) ACDC 50%, (d) BUSI Ultrasound; independent y-axes; N/A = no same-A100 control.
ACDC 25% is omitted here (no same-A100 controls) and stays in Table 2.
Final files are written only when Synapse and BUSI FractalDB-1k have all three seeds; otherwise *_PROVISIONAL files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
J = json.load(open(HERE / "data" / "ch6_results.json"))
METHODS = [("scratch", "Scratch", "#8a8a8a"), ("imagenet", "ImageNet", "#0072B2"),
           ("fractaldb60", "FractalDB-60", "#E69F00"), ("fractaldb1k", "FractalDB-1k", "#009E73")]
SEED_MARK = {"42": ("o", "Seed 42"), "3407": ("s", "Seed 3407"), "2026": ("^", "Seed 2026")}
PANELS = [("(a) Synapse CT", J["synapse"]["val"]), ("(b) ACDC 100%", J["acdc"]["100"]), ("(c) ACDC 50%", J["acdc"]["50"]),
          ("(d) BUSI Ultrasound", J["busi"]["val"])]
complete = all(len(PANELS[i][1].get("fractaldb1k", {})) == 3 for i in (0, 3)) and not J.get("pending")
suffix = "" if complete else "_PROVISIONAL"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 9,
    "axes.labelsize": 9.5, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 3})
fig, axes = plt.subplots(1, 4, figsize=(9.6, 4.1), gridspec_kw={"wspace": 0.40})
for ax, (title, tab) in zip(axes, PANELS):
    ax.set_title(title, loc="left", fontweight="bold", pad=6)
    allv, xl = [], []
    for i, (key, name, col) in enumerate(METHODS):
        vals = {s: r["val_dice"] * 100 for s, r in tab.get(key, {}).items()}
        if not vals:
            xl.append("N/A")
            continue
        allv += list(vals.values())
        ax.hlines(np.mean(list(vals.values())), i - 0.34, i + 0.34, color=col, lw=3.0, zorder=2)
        for s, v in vals.items():
            ax.scatter(i + {"42": -0.16, "3407": 0.0, "2026": 0.16}[s], v, marker=SEED_MARK[s][0], s=26, color=col,
                       edgecolor="white", linewidth=0.6, zorder=3)
        xl.append(f"n={len(vals)}")
    ax.set_xticks(range(4)); ax.set_xticklabels(xl, fontsize=8); ax.set_xlim(-0.6, 3.6)
    lo, hi = min(allv), max(allv)
    step = next(st for st in (1, 2, 4, 5) if (hi - lo + 2) / st <= 6)
    y0 = np.floor((lo - 0.6) / step) * step; y1 = np.ceil((hi + 0.6) / step) * step
    ax.set_ylim(y0, y1); ax.set_yticks(np.arange(y0, y1 + 0.5 * step, step))
    ax.grid(axis="y", color="#dcdcdc", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("Validation Dice (%)")
handles = [Patch(color=c, label=n) for _, n, c in METHODS] + \
          [Line2D([], [], marker=m, ls="", color="#555555", markersize=5.5, label=l) for m, l in SEED_MARK.values()] + \
          [Line2D([], [], color="#555555", lw=3.0, label="Horizontal bar = Mean")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9, handlelength=1.6, columnspacing=1.8)
fig.subplots_adjust(left=0.065, right=0.995, top=0.77, bottom=0.10)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig6_7_cross_modality_init{suffix}.{ext}", dpi=300, facecolor="white")
CAP = r"""\caption{Cross-modality comparison of initialization strategies for BiUMamba (E2\_modify\_2), all trained and validated on the same Hakusan NVIDIA A100 GPU. Each panel shows the best \emph{validation} Dice (\%) (validation split only; no test-set results are shown) for Scratch, ImageNet, FractalDB-60 and FractalDB-1k pre-training on (a) Synapse CT, (b) ACDC with 100\% labels, (c) ACDC with 50\% labels and (d) BUSI ultrasound. Horizontal bars are means over the available seeds; markers are individual seeds (circle: 42, square: 3407, triangle: 2026), and $n$ below each column is the number of seeds. ImageNet and FractalDB-1k have all three seeds on Synapse and BUSI, and FractalDB-1k has all three seeds on ACDC; the same-A100 ACDC controls (Scratch, ImageNet, FractalDB-60) have two seeds (3407 and 2026) because their seed-42 runs were trained on an RTX 4090. N/A indicates that no same-A100 control is available (BUSI: Scratch and FractalDB-60); RTX 4090 runs are not mixed in. ACDC with 25\% labels has no same-A100 controls and is reported in Table~\ref{tab:acdc_transfer_fractions} only. Each panel uses its own, independent y-axis scale. No significance test was run.}
"""
(HERE / f"fig6_7_caption{suffix}.tex").write_text(CAP)
print("saved", suffix or "FINAL", {t: {k: len(v) for k, v in tab.items()} for t, tab in PANELS})
