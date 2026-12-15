#!/usr/bin/env python3
"""BUSI malignant candidate contact sheet for thesis Figure 2.3 (candidates only, not the final figure).
Candidates were chosen by viewing training-split malignant images + GT masks (shortlisted with GT-mask shape metrics:
solidity, perimeter^2/(4*pi*area), convexity defects). No model predictions or per-case scores were used.
Each case: original (unmodified) | GT mask (unmodified) | original with yellow GT contour (overlay for viewing only).
"""
import json, hashlib
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["font.family"] = "DejaVu Sans"
ROOT = Path(__file__).resolve().parent.parent
CAND = json.load(open(ROOT/"busi/busi_candidates.json"))
n = len(CAND); cols = 2; rows = (n + cols - 1)//cols
fig = plt.figure(figsize=(16, 2.55*rows + 0.9), facecolor="white")
fig.suptitle("BUSI malignant candidates (training split only, busi_v1_clean, seed 42) - candidate sheet for Figure 2.3, not final.   Panels: original | GT mask | original + yellow GT contour (overlay for viewing only)", fontsize=10, y=0.995)
gs = fig.add_gridspec(rows, cols, hspace=0.32, wspace=0.04, left=0.01, right=0.99, top=0.955, bottom=0.01)
for i, c in enumerate(CAND):
    r, k = divmod(i, cols)
    sub = gs[r, k].subgridspec(1, 3, wspace=0.03)
    im = cv2.imread(str(ROOT/"busi"/"originals"/c["image_file"]), cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(str(ROOT/"busi"/"originals"/c["mask_file"]), cv2.IMREAD_GRAYSCALE)
    rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB); cs, _ = cv2.findContours((mk > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ov = rgb.copy(); cv2.drawContours(ov, cs, -1, (255, 255, 0), 2)
    for j, (a, cm) in enumerate([(im, "gray"), (mk, "gray"), (ov, None)]):
        ax = fig.add_subplot(sub[0, j]); ax.imshow(a, cmap=cm, vmin=0 if cm else None, vmax=255 if cm else None); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.4)
        if j == 0:
            ax.set_title(f"{c['label']}  {c['case_id']}   |   {c['image_file']}   |   {im.shape[1]}x{im.shape[0]} px   |   split: train\n{c['note']}", fontsize=8, loc="left", pad=3)
fig.savefig(ROOT/"busi_malignant_candidates.png", dpi=130, facecolor="white"); fig.savefig(ROOT/"busi_malignant_candidates.pdf", facecolor="white")
print("saved")
