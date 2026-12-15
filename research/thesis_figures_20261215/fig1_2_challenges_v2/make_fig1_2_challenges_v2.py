#!/usr/bin/env python3
"""Thesis Figure 1.2 "Challenges in Medical Image Segmentation" - version 2 (refined titles/legend).

v2 changes vs v1: new row titles/subtitles (no statistics in the figure), legend reduced to four entries,
footnote removed, larger legend font and thicker dashed GT boundaries. Layout, cases, colours, masks, ROI boxes and xN labels unchanged.
--altb renders the additional candidate version whose row (b) uses BUSI group_0369 (blurrier boundary).
Outputs: Fig_1_2_Challenges_v2.{pdf,png} and fig1_2_v2_case_record.json (altB: Fig_1_2_Challenges_v2_altB.{pdf,png}, fig1_2_v2_altB_case_record.json).

Rows : (a) Low Tissue Contrast  - Synapse CT, pancreas
       (b) Unclear Boundaries   - BUSI ultrasound, lesion with blurry margin + speckle
       (c) Small Lesions        - BUSI ultrasound, lesion = small fraction of the image
Cols : Original Image (+ yellow box = enlarged region) | Ground Truth (semi-transparent mask) | Enlarged Region (grayscale + dashed GT boundary)
Only REAL images and REAL ground-truth masks are used. No model prediction, no training, no generated/edited pixels.
Display-only operations: grayscale conversion, square windows, bicubic up-sampling of the image, bilinear up-sampling of the binary mask
(contour/overlay at 0.5), alpha blending. Fidelity of the smooth mask vs. nearest-neighbour up-sampling is recorded (Dice).

Usage: python make_fig1_2_challenges.py [--data DATA_DIR] [--out OUT_DIR]      (default DATA_DIR = ./data_fig1_2 next to this script)
"""
import argparse, csv, datetime, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage as ndi

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data_fig1_2"))
ap.add_argument("--out", default=str(HERE))
ap.add_argument("--altb", action="store_true", help="candidate version with row (b) = BUSI group_0369")
args = ap.parse_args()
DATA, OUT = Path(args.data), Path(args.out)

NAVY, GREY = "#16334c", "#4a5b6b"
PANC = "#e7298a"                 # pancreas colour of Fig. 1.1 v2 (Synapse legend)
BUSI_YELLOW = "#F5D033"          # lesion colour of Fig. 1.1 v2 / Fig. 6.8 / 6.9
BOX_YELLOW = "#FFE600"           # enlarged-region box (drawn solid, with dark edging; the masks are never boxed)
S = 1000                         # display resolution of one square cell (px)  -> ~400 dpi at 2.45 in
CELL = 2.45

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def square_window(bbox, shape, factor, min_side=0):
    """bbox=(r0,r1,c0,c1); returns square window (r0,r1,c0,c1) of side factor*max(bbox side), clipped & shifted to stay inside the image."""
    r0, r1, c0, c1 = bbox
    side = max(max(r1 - r0, c1 - c0) * factor, min_side); side = int(round(min(side, min(shape))))
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    a = int(round(min(max(rc - side / 2, 0), shape[0] - side))); b = int(round(min(max(cc - side / 2, 0), shape[1] - side)))
    return a, a + side, b, b + side

def up_gray(g, k):
    h, w = g.shape
    W_, H_ = int(round(w * k)), int(round(h * k))
    return np.asarray(Image.fromarray((g * 255).clip(0, 255).astype(np.uint8)).resize((W_, H_), Image.BICUBIC)) / 255.0

def up_mask(m, shape):
    """bilinear up-sampling of a binary mask to display size; returns float prob map and its 0.5-threshold."""
    p = ndi.zoom(m.astype(np.float32), (shape[0] / m.shape[0], shape[1] / m.shape[1]), order=1)
    return p, p >= 0.5

def fidelity(m, prob):
    near = np.asarray(Image.fromarray(m.astype(np.uint8)).resize((prob.shape[1], prob.shape[0]), Image.NEAREST)) > 0
    s = prob >= 0.5
    return float(2 * (s & near).sum() / max(s.sum() + near.sum(), 1))

def blend(g, mask, color, alpha, outline=False):
    rgb = np.repeat(g[..., None], 3, axis=2); out = rgb.copy()
    col = np.array(matplotlib.colors.to_rgb(color))
    out[mask] = (1 - alpha) * rgb[mask] + alpha * col
    if outline:
        edge = mask & ~ndi.binary_erosion(mask, iterations=3); out[edge] = col
    return out

# ------------------------------------------------------------------ load the three real cases
cases = {}
# (a) Synapse case0007 slice 105 (train_npz) - array.T = standard radiological view (as in Fig. 1.1 v2)
f = DATA / "synapse" / "case0007_slice105.npz"; z = np.load(f)
cases["a"] = dict(img=z["image"].astype(np.float32).T, mask=(z["label"].astype(int).T == 6), color=PANC, alpha=0.55, outline=False, file=f)
# (b),(c) BUSI
man = {r["group_id"]: r for r in csv.DictReader(open(DATA / "busi_manifest_trainval.csv"))}
def busi(gid, key):
    r = man[gid]; assert r["split"] in ("train", "validation")           # test split can never be loaded
    fi, fm = DATA / "busi" / r["image_relpath"], DATA / "busi" / r["mask_relpaths"]
    assert sha(fi) == r["image_sha256"] and sha(fm) == r["mask_sha256"], "source file hash mismatch"
    img = np.asarray(Image.open(fi).convert("L")).astype(np.float32) / 255.0
    m = np.asarray(Image.open(fm).convert("L")) > 127
    cases[key] = dict(img=img, mask=m, color=BUSI_YELLOW, alpha=0.70, outline=True, file=fi, mask_file=fm, row=r)
BUSI_B = "group_0369" if args.altb else "group_0075"
busi(BUSI_B, "b"); busi("group_0149", "c")
cases["a"]["mask_file"] = f

# enlarged windows (display only; rule: square window around the GT bounding box, factor per row)
FACTOR = {"a": 1.45, "b": 1.30, "c": 2.40}; MINSIDE = {"a": 0, "b": 0, "c": 96}
STEM = "Fig_1_2_Challenges_v2_altB" if args.altb else "Fig_1_2_Challenges_v2"
rec = {"figure": STEM, "version": "v2" + (" altB" if args.altb else ""), "cases": {}}
panels = {}
for k, c in cases.items():
    img, m = c["img"], c["mask"]; h, w = img.shape
    ys, xs = np.nonzero(m); bbox = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    r0, r1, c0, c1 = square_window(bbox, img.shape, FACTOR[k], MINSIDE[k])
    kk = S / max(h, w)
    g_full = up_gray(img, kk); p_full, m_full = up_mask(m, g_full.shape)
    sub, subm = img[r0:r1, c0:c1], m[r0:r1, c0:c1]
    g_zoom = up_gray(sub, S / sub.shape[0]); p_zoom, _ = up_mask(subm, g_zoom.shape)
    panels[k] = dict(orig=g_full, gt=blend(g_full, m_full, c["color"], c["alpha"], c["outline"]), zoom=g_zoom, zoom_prob=p_zoom, box=(c0, r0, c1 - c0, r1 - r0), size=(h, w), mag=S / sub.shape[0] / kk)
    c["fid_full"], c["fid_zoom"] = fidelity(m, p_full), fidelity(subm, p_zoom)
    c["window"] = [int(r0), int(r1), int(c0), int(c1)]; c["area_pct"] = float(m.mean() * 100); c["bbox_wh"] = [int(bbox[3] - bbox[2]), int(bbox[1] - bbox[0])]

# ------------------------------------------------------------------ selection record (re-derived from the stored metrics)
scan = json.load(open(DATA / "synapse_pancreas_contrast_scan.json"))   # [slice, panc_px, HU_panc, HU_soft_ring, dHU_soft, dHU_allring, sd_panc, sd_ring, soft_frac]
scan.sort(key=lambda t: abs(t[4]))
big = [t for t in scan if t[1] >= 1000]
bm = json.load(open(DATA / "busi_metrics.json"))
def rank(v, rev=False):
    s = sorted(range(len(v)), key=lambda i: v[i], reverse=rev); r = [0] * len(v)
    for n, i in enumerate(s): r[i] = n
    return r
pool = [x for x in bm if 2 <= x["area_pct"] <= 30 and x["contrast"] >= 15 and x["speckle_cv"] == x["speckle_cv"]]
for x, a, b in zip(pool, rank([x["sharp"] for x in pool]), rank([x["speckle_cv"] for x in pool], True)): x["rank_sum"] = a + b
pool.sort(key=lambda x: x["rank_sum"])
med_sharp = float(np.median([x["sharp"] for x in pool])); med_spk = float(np.median([x["speckle_cv"] for x in pool]))
small = sorted([x for x in bm if x["area_pct"] < 1.0 and min(x["bbox_wh"]) >= 14 and x["contrast"] >= 10], key=lambda x: x["area_pct"])
cb = next(x for x in bm if x["group_id"] == BUSI_B)   # row (b) case actually drawn
cc_ = next(x for x in bm if x["group_id"] == "group_0149")
syn = next(t for t in scan if t[0] == "case0007_slice105")

rec["selection"] = dict(
    synapse_row_a=dict(
        rule="Hakusan read-only scan of all 18 Synapse TRAIN cases (train_npz, 373 slices with pancreas>=500 px). Pancreas (label 6) vs. a surrounding ring (8 px dilation minus 1 px dilation); "
             "dHU_soft = mean(pancreas) - mean(soft-tissue ring pixels, -65..195 HU-eq.); dHU_all = same vs. all body ring pixels. HU-eq = -125 + 400*I (standard window of the TransUNet npz data; assumption). "
             "Lowest |dHU_soft| among slices with >=1000 pancreas pixels, then checked visually (pancreas visibly merged with neighbours).",
        chosen=dict(slice=syn[0], pancreas_px=syn[1], mean_HU_eq_pancreas=syn[2], mean_HU_eq_soft_ring=syn[3], dHU_soft=syn[4], dHU_all_ring=syn[5], sd_pancreas=syn[6], sd_ring=syn[7], soft_fraction_of_ring=syn[8]),
        top10_overall_by_abs_dHU_soft=[dict(zip(["slice", "px", "HU_P", "HU_ring", "dHU_soft", "dHU_all", "sdP", "sdR", "softfrac"], t)) for t in scan[:10]],
        top10_with_ge1000_px=[dict(zip(["slice", "px", "HU_P", "HU_ring", "dHU_soft", "dHU_all", "sdP", "sdR", "softfrac"], t)) for t in big[:10]],
        median_abs_dHU_soft_all_slices=float(np.median([abs(t[4]) for t in scan])),
        viewed_candidates=["case0007_slice105", "case0027_slice054", "case0027_slice056", "case0039_slice069", "case0031_slice045", "case0028_slice059", "case0023_slice063", "case0033_slice062"]),
    busi_row_b=dict(
        rule="Pool = BUSI train+validation (busi_v1_clean manifest, test rows removed; non-normal, one mask), lesion area 2-30 %, inside/outside contrast >= 15 gray levels. "
             "sharpness index = mean Gaussian(sigma=2) gradient magnitude on the GT boundary / |mean inside - mean outside| (lower = blurrier); "
             "speckle CV = median 7x7 local std/mean of the tissue >=10 px outside the lesion (higher = noisier). rank_sum = rank(sharpness ascending) + rank(speckle descending). "
             "Chosen = best rank_sum among cases with empty annotation column, no burned-in glyph pixels (>235) in the image border, lesion not touching the image edge and an image of normal size (>=500 px).",
        chosen=dict(group_id=cb["group_id"], sharpness=cb["sharp"], speckle_cv=cb["speckle_cv"], contrast=cb["contrast"], area_pct=cb["area_pct"], rank_sum=next(x["rank_sum"] for x in pool if x["group_id"] == cb["group_id"]), pool_size=len(pool)),
        pool_median=dict(sharpness=med_sharp, speckle_cv=med_spk),
        top14=[{k: x[k] for k in ("group_id", "cls", "split", "annotation", "area_pct", "sharp", "speckle_cv", "contrast", "rank_sum")} for x in pool[:14]],
        skipped_better_ranked=dict(group_0482="annotation=doppler", group_0423="annotation empty, rank_sum 69, but the image is only 190x335 px and the lesion is 9 px from the right edge", group_0474="annotation=pictogram", group_0391="burned-in glyph pixels in the border"),
        viewed_candidates=["group_0423", "group_0391", "group_0075", "group_0366", "group_0150", "group_0316", "group_0369", "group_0041"],
        rejected_after_viewing=dict(group_0366="rank 6 and clean, but the lesion occupies 19 % of the image so the enlarged window would cover the whole image (x1.4)", group_0150="clear boundary on visual check", group_0316="clear boundary on visual check")),
    busi_row_c=dict(
        rule="BUSI train+validation, lesion area < 1 % of the image, bounding box >= 14 px both sides, contrast >= 10; smallest areas listed; chosen = smallest-area case with empty annotation, clean image border, "
             "zero near-white (>235) pixels in the whole image (no burned-in glyphs): group_0070 (val, 1.03 %), group_0071 (0.89 %), group_0149 (0.75 %) -> smallest = group_0149. Smaller cases were rejected: group_0122 (0.28 %, a second unlabeled dark spot), group_0124 (0.56 %, 82 glyph pixels), group_0047/0138/0136/0121/0029 (glyph pixels).",
        chosen=dict(group_id=cc_["group_id"], area_pct=cc_["area_pct"], bbox_wh=cc_["bbox_wh"], image_wh=[cc_["w"], cc_["h"]]),
        smallest25=[{k: x[k] for k in ("group_id", "cls", "split", "annotation", "area_pct", "bbox_wh", "contrast")} for x in small[:25]]))

# ------------------------------------------------------------------ figure
FW, FH = 9.0, 11.2
XS = [0.45, 3.25, 6.05]
fig = plt.figure(figsize=(FW, FH), facecolor="white")
fx = lambda x: x / FW; fy = lambda y: y / FH
for x, t in zip(XS, ["Original Image", "Ground Truth", "Enlarged Region"]):
    fig.text(fx(x + CELL / 2), fy(10.92), t, ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
rows = [("a", "(a) Low Tissue Contrast", "Synapse CT \u00b7 Pancreas and surrounding tissues"),
        ("b", "(b) Unclear Boundaries", "BUSI Ultrasound \u00b7 Unclear lesion boundaries and speckle noise"),
        ("c", "(c) Small Lesion Size", "BUSI Ultrasound \u00b7 Lesion area: 0.75% of the image")]
assert "%.2f" % cases["c"]["area_pct"] == "0.75", cases["c"]["area_pct"]   # the printed area must match the data
TOP0, PITCH = 10.55, 3.1
halo = [pe.Stroke(linewidth=2.8, foreground="#102030", alpha=0.85), pe.Normal()]
for ri, (k, title, sub) in enumerate(rows):
    top = TOP0 - ri * PITCH; P = panels[k]; c = cases[k]
    fig.text(fx(XS[0] - 0.1), fy(top), title, ha="left", va="center", fontsize=11, fontweight="bold", color=NAVY)
    fig.text(fx(XS[0] - 0.1), fy(top - 0.24), sub, ha="left", va="center", fontsize=8.5, color=GREY)
    for ci, key in enumerate(["orig", "gt", "zoom"]):
        ax = fig.add_axes([fx(XS[ci]), fy(top - 0.45 - CELL), CELL / FW, CELL / FH])
        im = P[key]; h, w = im.shape[:2]; side = max(h, w)
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest", extent=(0, w, h, 0))
        ax.set_xlim(w / 2 - side / 2, w / 2 + side / 2); ax.set_ylim(h / 2 + side / 2, h / 2 - side / 2); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, ec="#9aa3ab", lw=0.5))
        if key == "orig":       # yellow box: enlarged region, in source-pixel coordinates mapped to display pixels
            x0, y0, bw, bh = P["box"]; s = w / P["size"][1]
            ax.add_patch(Rectangle((x0 * s, y0 * s), bw * s, bh * s, fill=False, ec=BOX_YELLOW, lw=1.6, ls="-", path_effects=halo))
        if key == "zoom":       # thin dashed GT boundary, original grayscale underneath
            ax.contour(np.arange(w) + 0.5, np.arange(h) + 0.5, P["zoom_prob"], levels=[0.5], colors=[c["color"]], linewidths=2.0, linestyles=[(0, (4, 2.5))])
            ax.text(w - 12, h - 14, "\u00d7%.1f" % P["mag"], ha="right", va="bottom", fontsize=9, color="white", fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="#102030")])

# legend (all vector): four entries, larger font, thicker dashed sample
LY = 0.95
LFS = 12.5
def swatch(x, y, color, alpha, label):
    fig.add_artist(Rectangle((fx(x), fy(y - 0.10)), 0.38 / FW, 0.20 / FH, transform=fig.transFigure, fc=color, ec="none", alpha=alpha))
    fig.text(fx(x + 0.50), fy(y), label, ha="left", va="center", fontsize=LFS, color=NAVY)
swatch(0.40, LY + 0.16, PANC, 0.7, "Pancreas")
swatch(0.40, LY - 0.22, BUSI_YELLOW, 0.8, "Breast Lesion")
x2 = 4.35
fig.add_artist(Rectangle((fx(x2), fy(LY + 0.16 - 0.10)), 0.38 / FW, 0.20 / FH, transform=fig.transFigure, fill=False, ec=BOX_YELLOW, lw=2.2, path_effects=halo))
fig.text(fx(x2 + 0.50), fy(LY + 0.16), "Region of Interest (ROI)", ha="left", va="center", fontsize=LFS, color=NAVY)
# single dashed-line entry: two-colour sample (pancreas colour, then lesion colour) matching the dashed boundaries in the panels
fig.add_artist(Line2D([fx(x2), fx(x2 + 0.19)], [fy(LY - 0.22)] * 2, transform=fig.transFigure, color=PANC, ls=(0, (3, 1.8)), lw=2.4))
fig.add_artist(Line2D([fx(x2 + 0.19), fx(x2 + 0.38)], [fy(LY - 0.22)] * 2, transform=fig.transFigure, color=BUSI_YELLOW, ls=(0, (3, 1.8)), lw=2.4, path_effects=[pe.Stroke(linewidth=3.6, foreground="#7a6a10"), pe.Normal()]))
fig.text(fx(x2 + 0.50), fy(LY - 0.22), "Ground Truth Boundary", ha="left", va="center", fontsize=LFS, color=NAVY)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"{STEM}.pdf", facecolor="white", dpi=400)
fig.savefig(OUT / f"{STEM}.png", dpi=600, facecolor="white")
Image.MAX_IMAGE_PIXELS = None
_im = Image.open(OUT / f"{STEM}.png").convert("RGB"); _im.save(OUT / f"{STEM}.png", dpi=(600, 600), optimize=True)

# ------------------------------------------------------------------ case record
names = {"a": "Synapse", "b": "BUSI", "c": "BUSI"}
for k, c in cases.items():
    d = dict(dataset=names[k], file=str(Path(c["file"]).relative_to(DATA)), sha256_image=sha(c["file"]), window_rows_cols_in_source_px=c["window"], enlarge_factor_rule=FACTOR[k],
             magnification=round(panels[k]["mag"], 2), area_pct_of_image=round(c["area_pct"], 4), gt_bbox_wh_px=c["bbox_wh"], render_fidelity_dice_full=round(c["fid_full"], 4), render_fidelity_dice_enlarged=round(c["fid_zoom"], 4))
    if k == "a":
        d.update(case="case0007", slice_index=105, split="train (Synapse train_npz; not a test case)", label_used="6 = Pancreas (synapse_v1 frozen mapping)", orientation="array.T (radiological view)",
                 hakusan_path="/home/s2530007/BiUMamba/datasets/Synapse/train_npz/case0007_slice105.npz", note="same patient (case0007) as Fig. 1.1 v2, different slice")
    else:
        r = c["row"]
        d.update(group_id=r["group_id"], sample_id=r["sample_id"], class_name_from_dataset=r["class_name"], split=r["split"], sha256_mask=sha(c["mask_file"]), manifest_annotation=r["annotation"] or "(none)",
                 image_size_wh=[int(c["img"].shape[1]), int(c["img"].shape[0])], hakusan_path="/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/" + r["image_relpath"],
                 note="class label is recorded here only; the figure makes no benign/malignant or diagnostic claim")
    rec["cases"][{"a": "row_a", "b": "row_b", "c": "row_c"}[k]] = d
rec["colors"] = dict(pancreas=PANC, busi_lesion=BUSI_YELLOW, box=BOX_YELLOW, box_style="solid 1.6 pt with dark edging", boundary_style="dashed (4,2.5) 0.9 pt in mask color", mask_alpha={"synapse": 0.55, "busi": 0.70 + 0.0})
rec["layout"] = dict(figure_in=[FW, FH], cell_in=CELL, display_px_per_cell=S, embedded_image_dpi_pdf=round(S / CELL), png_dpi=600,
                     aspect="no stretching: Synapse square (uncropped); BUSI images shown in full, letter-boxed with white in the square cell; enlarged windows are square")
rec["created"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
rec["v2_changes"] = dict(row_texts={t: sub for _, t, sub in rows}, statistics_removed_from_figure=["0.4 HU-eq.", "edge sharpness", "pool median", "speckle CV"], legend=["Pancreas", "Breast Lesion", "Region of Interest (ROI)", "Ground Truth Boundary"], footnote="removed", legend_fontsize=LFS, dashed_boundary_linewidth_pt=2.0, legend_dashed_sample="two-colour (pancreas pink, lesion yellow), 2.4 pt")
if args.altb:
    rec["altB"] = dict(reason="candidate with a blurrier lesion boundary for row (b); main v2 keeps group_0075", group_id="group_0369", metrics_alt=dict(sharpness=cb["sharp"], speckle_cv=cb["speckle_cv"], contrast=cb["contrast"], area_pct=cb["area_pct"]),
                       metrics_main_group_0075=dict(sharpness=next(x["sharp"] for x in bm if x["group_id"] == "group_0075"), speckle_cv=next(x["speckle_cv"] for x in bm if x["group_id"] == "group_0075"), contrast=next(x["contrast"] for x in bm if x["group_id"] == "group_0075"), area_pct=next(x["area_pct"] for x in bm if x["group_id"] == "group_0075")),
                       caveat="group_0369 has a blurrier boundary (sharpness 0.063 vs 0.082) and an irregular outline, but lower speckle CV (0.103 vs 0.132) and a large lesion (23.5 % of image), so the enlarged panel is only x1.2 and the ROI box covers most of the image. Better-ranked blurry cases were excluded: doppler/pictogram annotation, tiny images, burned-in glyphs, or lesion touching the edge.")
json.dump(rec, open(OUT / ("fig1_2_v2_altB_case_record.json" if args.altb else "fig1_2_v2_case_record.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps({k: {kk: v[kk] for kk in ("area_pct_of_image", "magnification", "render_fidelity_dice_full", "render_fidelity_dice_enlarged")} for k, v in rec["cases"].items()}, indent=1))
print(rec["selection"]["busi_row_b"]["chosen"]); print(rec["selection"]["synapse_row_a"]["chosen"])
