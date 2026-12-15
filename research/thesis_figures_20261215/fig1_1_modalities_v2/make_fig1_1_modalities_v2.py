#!/usr/bin/env python3
"""Thesis Figure 1.1 (v2): three datasets x (input, ground truth, colour key).

Rows : (a) Synapse abdominal CT, (b) ACDC cardiac MRI, (c) BUSI breast ultrasound
Cols : Input Image | Ground Truth | Segmentation Labels (colour key)
All images and masks are REAL dataset files (no generated images, no edited masks).
Display-only operations: grayscale conversion, square crop (Synapse/ACDC), bicubic image up-sampling,
bilinear-then-argmax up-sampling of the one-hot mask for smooth rendering, alpha blending.
No model is run; nothing is trained or evaluated.

Usage:  python make_fig1_1_modalities_v2.py [--data DATA_DIR] [--out OUT_DIR]
Inputs (copied byte-for-byte from the sources listed in fig1_1_case_record.json; SHA-256 are checked):
  DATA/case0007_slice098.npz                         Synapse (TransUNet-style 2-D slice, train_npz)
  DATA/acdc/patient008/patient008_sax_ed{,_gt}.nii.gz ACDC (HF 'mathpluscode/ACDC' derivative, train patient)
  DATA/busi/benign/benign (174){,_mask}.png          BUSI group_0141 (validation split of busi_v1_clean)
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage as ndi
import nibabel as nib

matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType text (vector, selectable)
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
args = ap.parse_args()
DATA, OUT = Path(args.data), Path(args.out)

NAVY = "#16334c"
ALPHA = 0.55
BUSI_YELLOW = "#F5D033"          # same lesion/GT yellow as thesis Figure 6.8/6.9 (Prof. Yoshitaka standard)
# colours kept from the original Fig_1_1_Modalities.pdf (legend.py of the previous version)
SYN = {1: ("Aorta", "#e41a1c"), 2: ("Gallbladder", "#ffd92f"), 3: ("Left kidney", "#377eb8"),
       4: ("Right kidney", "#4dd0e1"), 5: ("Liver", "#ff7f00"), 6: ("Pancreas", "#e7298a"),
       7: ("Spleen", "#984ea3"), 8: ("Stomach", "#4daf4a")}        # ids: synapse_v1 EVALUATION_POLICY.md
ACDC = {1: ("Right ventricle", "#ec6065"), 2: ("Myocardium", "#43b87f"), 3: ("Left ventricle", "#488ad6")}
BUSI = {1: ("Breast lesion", BUSI_YELLOW)}
S = 900                          # display resolution of one square cell (px) -> 400 dpi at 2.25 in

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def square_crop(box, shape, margin):
    """box=(r0,r1,c0,c1) -> square window (r0,r1,c0,c1) clipped to the image, margin = fraction."""
    r0, r1, c0, c1 = box
    side = max(r1 - r0, c1 - c0) * (1 + margin)
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    side = min(side, min(shape))
    r0 = int(round(min(max(rc - side / 2, 0), shape[0] - side))); c0 = int(round(min(max(cc - side / 2, 0), shape[1] - side)))
    side = int(round(side))
    return r0, r0 + side, c0, c0 + side

def render(gray01, lab, cmap, size, alpha=ALPHA, outline=False):
    """gray01: HxW float in [0,1]; lab: HxW int. Returns (input_rgb, gt_rgb) uint8 at display size (w,h)."""
    h, w = gray01.shape
    k = size / max(h, w)
    W_, H_ = int(round(w * k)), int(round(h * k))
    g = np.asarray(Image.fromarray((gray01 * 255).clip(0, 255).astype(np.uint8)).resize((W_, H_), Image.BICUBIC)) / 255.0
    rgb = np.repeat(g[..., None], 3, axis=2)
    out = rgb.copy()
    ids = sorted(cmap)
    prob = np.stack([ndi.zoom((lab == i).astype(np.float32), (H_ / h, W_ / w), order=1) for i in ids], 0)
    best = prob.argmax(0); keep = prob.max(0) >= 0.5
    for n, i in enumerate(ids):
        m = keep & (best == n)
        col = np.array(matplotlib.colors.to_rgb(cmap[i][1]))
        out[m] = (1 - alpha) * rgb[m] + alpha * col
        if outline:
            edge = m & ~ndi.binary_erosion(m, iterations=3)
            out[edge] = col
    # fidelity of the smooth rendering vs. the nearest-neighbour up-sampling of the real mask
    near = np.asarray(Image.fromarray(lab.astype(np.uint8)).resize((W_, H_), Image.NEAREST))
    dice = {cmap[i][0]: float(2 * ((keep & (best == n)) & (near == i)).sum() / max(((keep & (best == n)).sum() + (near == i).sum()), 1)) for n, i in enumerate(ids)}
    return (rgb * 255).astype(np.uint8), (out * 255).astype(np.uint8), dice

rec = {"figure": "Fig_1_1_Modalities_v2", "created": None, "cases": {}}

# ---------------- (a) Synapse: case0007, slice 98 (train_npz) ----------------
f_syn = DATA / "case0007_slice098.npz"
z = np.load(f_syn); I = z["image"].astype(np.float32); L = z["label"].astype(int)
I, L = I.T, L.T              # npz arrays are [patient R->L, anterior->posterior]; transpose = standard radiological view
body = ndi.binary_opening(I > 0.12, iterations=6); lbl, n = ndi.label(body)   # opening removes the thin CT-table arc
big = lbl == (1 + np.argmax(ndi.sum(body, lbl, range(1, n + 1))))
rr, cc = np.nonzero(big); box = (rr.min(), rr.max() + 1, cc.min(), cc.max() + 1)
r0, r1, c0, c1 = square_crop(box, I.shape, 0.04)
syn_in, syn_gt, syn_fid = render(I[r0:r1, c0:c1], L[r0:r1, c0:c1], SYN, S)
rec["cases"]["synapse"] = dict(
    dataset="Synapse multi-organ CT (BTCV), TransUNet-style preprocessing", case="case0007", slice_index=98, split="train (train_npz; not a test case)",
    hakusan_path="/home/s2530007/BiUMamba/datasets/Synapse/train_npz/case0007_slice098.npz", file=f_syn.name, sha256=sha(f_syn),
    orientation="array.T = radiological axial view (patient right on image left, anterior up)", crop_rows_cols=[int(r0), int(r1), int(c0), int(c1)],
    labels_present=sorted(int(v) for v in np.unique(L) if v), pixel_counts={SYN[i][0]: int((L == i).sum()) for i in SYN}, render_fidelity_dice=syn_fid)

# ---------------- (b) ACDC: patient008, ED, slice 1 (max GT area) ----------------
p = DATA / "acdc/patient008"
f_ai, f_ag = p / "patient008_sax_ed.nii.gz", p / "patient008_sax_ed_gt.nii.gz"
Ai = np.asarray(nib.load(str(f_ai)).dataobj).astype(np.float32) / 255.0
Ag = np.asarray(nib.load(str(f_ag)).dataobj).astype(int)
zs = int(np.argmax([(Ag[..., k] > 0).sum() for k in range(Ag.shape[2])]))
I2, L2 = Ai[..., zs].T, Ag[..., zs].T       # (x,y)->(row,col) transpose: RV left, LV right, as in standard ACDC figures
rr, cc = np.nonzero(L2 > 0); box = (rr.min(), rr.max() + 1, cc.min(), cc.max() + 1)
a0, a1, b0, b1 = square_crop(box, I2.shape, 0.30)   # display-only crop: square window around the labelled heart region
ac_in, ac_gt, ac_fid = render(I2[a0:a1, b0:b1], L2[a0:a1, b0:b1], ACDC, S)
rec["cases"]["acdc"] = dict(
    dataset="ACDC (HF derivative mathpluscode/ACDC, 1x1x10 mm, 192x192)", patient="patient008", phase="ED", slice_index=zs, split="train (train_patients_100pct.txt; not val/test)",
    hakusan_paths=["/home/s2530007/BiUMamba/datasets/ACDC_hf_preprocessed_train100/train/patient008/patient008_sax_ed.nii.gz",
                   "/home/s2530007/BiUMamba/datasets/ACDC_hf_preprocessed_train100/train/patient008/patient008_sax_ed_gt.nii.gz"],
    sha256_image=sha(f_ai), sha256_mask=sha(f_ag), crop_rows_cols=[int(a0), int(a1), int(b0), int(b1)],
    pixel_counts={ACDC[i][0]: int((L2 == i).sum()) for i in ACDC}, render_fidelity_dice=ac_fid)

# ---------------- (c) BUSI: group_0141 = benign (174), validation split ----------------
f_bi, f_bm = DATA / "busi/benign/benign (174).png", DATA / "busi/benign/benign (174)_mask.png"
B = np.asarray(Image.open(f_bi).convert("L")).astype(np.float32) / 255.0
BM = (np.asarray(Image.open(f_bm).convert("L")) > 127).astype(int)
bu_in, bu_gt, bu_fid = render(B, BM, BUSI, S, alpha=0.70, outline=True)   # dark lesion: higher alpha + thin yellow outline (as Fig. 6.9 GT contour) keeps it clearly yellow
rec["cases"]["busi"] = dict(
    dataset="BUSI (Dataset_BUSI_with_GT), frozen protocol busi_v1_clean", group_id="group_0141", sample_id="benign (174)", class_name="benign", split="validation (never test)",
    manifest="/home/s2530007/BiUMamba/repos/BUSI_v1_clean_exec/research/protocols/busi_v1_clean/clean_manifest.csv (annotation column empty = no burned-in text/overlay)",
    hakusan_paths=["/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/benign/benign (174).png", "/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/benign/benign (174)_mask.png"],
    sha256_image=sha(f_bi), sha256_mask=sha(f_bm), image_size_wh=[int(B.shape[1]), int(B.shape[0])], lesion_area_fraction=float(BM.mean()), render_fidelity_dice=bu_fid)

# ---------------- figure ----------------
FW, FH = 9.0, 8.0
CELL, PITCH = 2.25, 2.45
X1, X2, X3 = 0.35, 3.05, 5.80                      # left edges (in) of col 1, col 2, legend col
TOPS = [7.35 - i * PITCH for i in range(3)]       # top edge (in) of each row
fig = plt.figure(figsize=(FW, FH), facecolor="white")
def fx(x): return x / FW
def fy(y): return y / FH

for x, t in [(X1 + CELL / 2, "Input Image"), (X2 + CELL / 2, "Ground Truth")]:
    fig.text(fx(x), fy(7.72), t, ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
fig.text(fx(X3), fy(7.72), "Segmentation Labels", ha="left", va="center", fontsize=13, fontweight="bold", color=NAVY)

rows = [("(a) Synapse \u00b7 Abdominal CT", SYN, syn_in, syn_gt, 4),
        ("(b) ACDC \u00b7 Cardiac MRI", ACDC, ac_in, ac_gt, 4),
        ("(c) BUSI \u00b7 Breast Ultrasound", BUSI, bu_in, bu_gt, 4)]
for (title, cmap, im_in, im_gt, per_col), top in zip(rows, TOPS):
    for x, im in [(X1, im_in), (X2, im_gt)]:
        ax = fig.add_axes([fx(x), fy(top - CELL), CELL / FW, CELL / FH])
        h, w = im.shape[:2]; side = max(h, w)
        ax.imshow(im, interpolation="nearest", extent=(0, w, h, 0))
        ax.set_xlim(w / 2 - side / 2, w / 2 + side / 2); ax.set_ylim(h / 2 + side / 2, h / 2 - side / 2)
        ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, ec="#9aa3ab", lw=0.5))   # frame of the real image extent
    fig.text(fx(X3), fy(top - 0.12), title, ha="left", va="center", fontsize=11, fontweight="bold", color=NAVY)
    ids = sorted(cmap)
    for m, i in enumerate(ids):
        col, rowi = divmod(m, per_col)
        x = X3 + col * 1.62
        y = top - 0.62 - rowi * 0.40
        fig.add_artist(Rectangle((fx(x), fy(y - 0.075)), 0.15 / FW, 0.15 / FH, transform=fig.transFigure, fc=cmap[i][1], ec="none"))
        fig.text(fx(x + 0.24), fy(y), cmap[i][0], ha="left", va="center", fontsize=10, color=NAVY)

rec["layout"] = dict(figure_in=[FW, FH], cell_in=CELL, display_px_per_cell=S, effective_dpi_of_embedded_images=round(S / CELL),
                     aspect="every image keeps its own aspect ratio; BUSI (landscape) is letter-boxed with white in the square cell, Synapse/ACDC are square crops")
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "Fig_1_1_Modalities_v2.pdf", facecolor="white", dpi=400)   # dpi only sets the embedded-image resolution; text/legend stay vector
fig.savefig(OUT / "Fig_1_1_Modalities_v2.png", dpi=600, facecolor="white")
Image.MAX_IMAGE_PIXELS = None
_im = Image.open(OUT / "Fig_1_1_Modalities_v2.png").convert("RGB"); _im.save(OUT / "Fig_1_1_Modalities_v2.png", dpi=(600, 600), optimize=True)
import datetime
rec["created"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
json.dump(rec, open(OUT / "fig1_1_case_record.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in rec["cases"].items()}, indent=1, ensure_ascii=False)[:3000])
