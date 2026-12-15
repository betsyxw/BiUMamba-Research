#!/usr/bin/env python3
"""Figure 6.8: BUSI qualitative comparison (ImageNet vs FractalDB-1k), VALIDATION split only, seed 3407.
Colour scheme (Prof. Yoshitaka): GT = yellow; prediction panels: TP = yellow, FP = red, FN = cyan-blue, TN = original grayscale.
Inputs (copied read-only from Hakusan job 1272996, busi_fig6_8_val_qualitative_20261213):
  fig6_8_data/<group>_val.npz (network-input 224x224 frame: image_u8, gt, <run>_pred), fig6_8_data/selected_cases.json,
  fig6_8_data/per_case_val.csv. Cases were chosen by the pre-declared rule in fig6_8_hakusan_job/CASE_SELECTION_RULE.md.
Previous version: make_fig6_8_busi_qualitative_v1_backup.py."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

HERE = Path(__file__).resolve().parent
DD = HERE / "fig6_8_data"
SEED = "3407"
SEL = json.load(open(DD / "selected_cases.json"))
CSV = {r["group_id"]: r for r in csv.DictReader(open(DD / "per_case_val.csv", newline=""))}
YELLOW, RED, CYAN = "#F5D033", "#E53935", "#00B0FF"
ALPHA = 0.50   # semi-transparent fill so the ultrasound texture stays visible
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 9,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def dice(p, g):
    s = p.sum() + g.sum()
    return 2.0 * np.logical_and(p, g).sum() / s if s else 1.0

def blend(img, mask, color):
    for k, c in enumerate(to_rgb(color)):
        img[..., k] = np.where(mask, (1 - ALPHA) * img[..., k] + ALPHA * c, img[..., k])

def paint_gt(ax, img, gt):
    rgb = np.repeat((img / 255.0)[..., None], 3, axis=2)
    blend(rgb, gt, YELLOW)
    ax.imshow(rgb, interpolation="nearest")
    if gt.any():
        ax.contour(gt.astype(float), levels=[0.5], colors=[YELLOW], linewidths=0.9)

def paint_pred(ax, img, gt, pred):
    rgb = np.repeat((img / 255.0)[..., None], 3, axis=2)
    tp, fp, fn = pred & gt, pred & ~gt, gt & ~pred
    blend(rgb, tp, YELLOW); blend(rgb, fp, RED); blend(rgb, fn, CYAN)
    ax.imshow(rgb, interpolation="nearest")
    # crisp thin contours of the GT and prediction boundaries (same hue as the region they enclose)
    if gt.any():
        ax.contour(gt.astype(float), levels=[0.5], colors=["#8a7410"], linewidths=0.5)
    if pred.any():
        ax.contour(pred.astype(float), levels=[0.5], colors=["white"], linewidths=0.45, alpha=0.85)

def crop_box(masks, shape, margin=28, min_size=150):
    ys, xs = np.nonzero(np.logical_or.reduce(masks))
    cy, cx = (ys.mean(), xs.mean()) if len(ys) else (shape[0] / 2, shape[1] / 2)
    half = max(min_size, (np.ptp(ys) if len(ys) else 0) + 2 * margin, (np.ptp(xs) if len(xs) else 0) + 2 * margin) / 2
    half = min(half, shape[0] / 2)
    y0 = int(np.clip(cy - half, 0, shape[0] - 2 * half)); x0 = int(np.clip(cx - half, 0, shape[1] - 2 * half))
    return y0, int(y0 + 2 * half), x0, int(x0 + 2 * half)

cases = SEL["cases"]
fig, axes = plt.subplots(len(cases), 4, figsize=(7.2, 1.86 * len(cases) + 0.75))
cols = ["Ultrasound", "Ground truth", "ImageNet", "FractalDB-1k"]
for j, c in enumerate(cols):
    axes[0, j].set_title(c, fontsize=10, fontweight="bold", pad=5)
for i, case in enumerate(cases):
    g = case["group_id"]
    z = np.load(DD / f"{g}_val.npz")
    img, gt = z["image_u8"], z["gt"]
    pin, pfd = z[f"imagenet_seed{SEED}_pred"], z[f"fdb1k_seed{SEED}_pred"]
    if gt.any():  # displayed Dice must equal the job's per-case CSV (frozen evaluator)
        assert abs(dice(pin, gt) - float(CSV[g][f"imagenet_seed{SEED}_dice"])) < 1e-9
        assert abs(dice(pfd, gt) - float(CSV[g][f"fdb1k_seed{SEED}_dice"])) < 1e-9
    y0, y1, x0, x1 = crop_box([gt, pin, pfd], gt.shape)
    sl = (slice(y0, y1), slice(x0, x1))
    a = axes[i]
    a[0].imshow(img[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    paint_gt(a[1], img[sl], gt[sl])
    for ax, p, name in ((a[2], pin, "imagenet"), (a[3], pfd, "fdb1k")):
        paint_pred(ax, img[sl], gt[sl], p[sl])
        d = float(CSV[g][f"{name}_seed{SEED}_dice"])
        ax.text(0.03, 0.97, f"Dice {100*d:.1f}%", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="white",
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.62))
        if not p.any():
            ax.text(0.5, 0.06, "no lesion predicted", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55))
    a[0].text(0.03, 0.97, case["class_name"].capitalize(), transform=a[0].transAxes, ha="left", va="top", fontsize=8.5,
              color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.62))
    a[0].set_ylabel(f"({chr(97+i)}) {g.replace('group_', 'Case ')}", fontsize=8.5, labelpad=4)
    for ax in a:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=YELLOW, ec="#8a7410", label="GT / TP (True Positive)"),
                    Patch(fc=RED, ec="none", label="FP (False Positive)"),
                    Patch(fc=CYAN, ec="none", label="FN (False Negative)")],
           loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.53, 1.0),
           handlelength=1.6, handleheight=1.0, columnspacing=2.2)
fig.subplots_adjust(left=0.07, right=0.995, top=0.925, bottom=0.012, wspace=0.03, hspace=0.06)
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig6_8_busi_qualitative.{ext}", dpi=300, facecolor="white")
print("saved")
