#!/usr/bin/env python3
"""FractalDB-1k B_sub300 candidate contact sheet for thesis Figure 2.3 (candidates only, not the final figure).
Per class: up to 3 images from the class's B_sub300 members with weight index 00 and flip0 (same class folder), chosen as the highest ink fraction, shown in 'count' order.
Display only: stored fractal pixel value 127 -> linear display window 0..127 -> black..white. Files are unchanged."""
import json, shutil, hashlib
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["font.family"] = "DejaVu Sans"
ROOT = Path(__file__).resolve().parent.parent/"fractal"
cand = json.load(open(ROOT/"fractal_candidates.json")); ink = json.load(open(ROOT/"cand_ink_fraction.json"))
sel = {}
for c in cand:
    rows = sorted(ink[c["class_id"]], key=lambda r: -r[1])[:3]; sel[c["class_id"]] = sorted(r[0] for r in rows)
    for fn in sel[c["class_id"]]:
        (ROOT/"originals"/c["class_id"]).mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/"fd"/c["class_id"]/fn, ROOT/"originals"/c["class_id"]/fn)
json.dump(sel, open(ROOT/"selected_files.json", "w"), indent=1)
cols = 2; n = len(cand); rows_n = (n + cols - 1)//cols
fig = plt.figure(figsize=(16, 2.45*rows_n + 0.95), facecolor="white")
fig.suptitle("FractalDB-1k B_sub300 candidates (1,000 classes x 300 images, seed 42) - candidate sheet for Figure 2.3, not final.\nDisplay only: stored pixel value 127 shown with a linear 0-127 -> black-white window; image files are unmodified.", fontsize=10, y=0.997)
gs = fig.add_gridspec(rows_n, cols, hspace=0.30, wspace=0.04, left=0.01, right=0.99, top=0.93, bottom=0.01)
for i, c in enumerate(cand):
    r, k = divmod(i, cols); sub = gs[r, k].subgridspec(1, 3, wspace=0.03)
    for j in range(3):
        ax = fig.add_subplot(sub[0, j]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.4)
        if j < len(sel[c["class_id"]]):
            fn = sel[c["class_id"]][j]; a = cv2.imread(str(ROOT/"originals"/c["class_id"]/fn), cv2.IMREAD_GRAYSCALE)
            ax.imshow(a, cmap="gray", vmin=0, vmax=127, interpolation="bilinear")
            ax.set_title(fn.replace("_flip0.png", "") if j else f"{c['label']}  class {c['class_id']}  |  {fn.replace('_flip0.png','')}", fontsize=7.5, loc="left", pad=2)
            if j == 0: ax.text(0.0, 1.17, c["note"], transform=ax.transAxes, fontsize=8)
        else: ax.axis("off")
fig.savefig(ROOT.parent/"fractaldb_b_sub300_candidates.png", dpi=130, facecolor="white"); fig.savefig(ROOT.parent/"fractaldb_b_sub300_candidates.pdf", facecolor="white")
print("saved", sel)
