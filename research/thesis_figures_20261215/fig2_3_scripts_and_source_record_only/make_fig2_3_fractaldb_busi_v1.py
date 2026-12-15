#!/usr/bin/env python3
"""Figure 2.3 v1 - visual comparison of selected FractalDB-1k images and malignant BUSI lesions (3 rows x 3 columns).

(a) FractalDB-1k (B_sub300)   (b) BUSI ultrasound (training split)   (c) same BUSI image with the GT boundary as a thin solid yellow contour (no fill).
Originals in data_fig2_3_v1/ are byte-identical copies of the Hakusan files. No rotation, mirroring, stretching or warping.
FractalDB: full 362x362 image, one linear display window 0..127 -> black..white for all three (display only).
BUSI: one crop per case = square centred on the GT-mask bounding box (side = max side of the padded bbox, padding 15% of the larger bbox side,
shifted inside the image if needed); the SAME crop is used for (b) and (c). BUSI intensities are not changed.
Contour: marching-squares isoline at 0.5 of the binary mask (vector), yellow #FFFF00, thin line.

Usage: python make_fig2_3_fractaldb_busi_v1.py [--data DIR] [--out DIR]
"""
import argparse, json, hashlib, datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data_fig2_3_v1"))
ap.add_argument("--out", default=str(HERE))
args = ap.parse_args()
DATA, OUT = Path(args.data), Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

NAVY, TXT, YELLOW = "#16334c", "#111111", "#FFFF00"
ROWS = [  # (fractal label, class, fractal file, busi label, case, image, mask)
    ("F03", "00255", "fractaldb/00255_00_count_0_flip0.png", "B08", "malignant (179)", "busi/malignant (179).png", "busi/malignant (179)_mask.png"),
    ("F02", "00253", "fractaldb/00253_00_count_1_flip0.png", "B04", "malignant (16)",  "busi/malignant (16).png",  "busi/malignant (16)_mask.png"),
    ("F09", "00912", "fractaldb/00912_00_count_4_flip0.png", "B12", "malignant (59)",  "busi/malignant (59).png",  "busi/malignant (59)_mask.png"),
]
PAD_FRAC = 0.15

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def square_crop(mask):
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1   # bbox, x1/y1 exclusive
    bw, bh = x1 - x0, y1 - y0
    pad = int(round(PAD_FRAC * max(bw, bh)))
    side = max(bw, bh) + 2 * pad
    side = min(side, W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = int(round(cx - side / 2)); T = int(round(cy - side / 2))
    L = max(0, min(L, W - side)); T = max(0, min(T, H - side))
    return dict(left=L, top=T, right=L + side, bottom=T + side, side=side, mask_bbox_xyxy_exclusive=[x0, y0, x1, y1], pad_px=pad, image_size_wh=[W, H])

# geometry (inches)
S = 2.35          # panel side
GX = 0.14         # gap between columns
LABW = 1.62       # left label column
ML, MR, MB = 0.04, 0.04, 0.06
TOPH = 0.40       # title band
GY = 0.10
FW = ML + LABW + 3 * S + 2 * GX + MR
FH = MB + 3 * S + 2 * GY + TOPH
fig = plt.figure(figsize=(FW, FH), facecolor="white")

def axes_in(x, y, w, h):
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

xs = [ML + LABW + k * (S + GX) for k in range(3)]
for x, t in zip(xs, ["(a) FractalDB-1k", "(b) BUSI Ultrasound", "(c) Ground Truth Overlay"]):
    fig.text((x + S / 2) / FW, (FH - 0.24) / FH, t, ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY)

record_rows = []
for r, (fl, cls, ff, bl, case, bf, mf) in enumerate(ROWS):
    y = FH - TOPH - (r + 1) * S - r * GY
    fr = np.asarray(Image.open(DATA / ff).convert("L"))
    im = np.asarray(Image.open(DATA / bf).convert("L"))
    mk = np.asarray(Image.open(DATA / mf))
    if mk.ndim == 3: mk = mk[..., 0]
    mk = mk > 0
    assert mk.shape == im.shape, (mk.shape, im.shape)
    cr = square_crop(mk)
    L, T, R, B = cr["left"], cr["top"], cr["right"], cr["bottom"]
    imc = im[T:B, L:R]; mkc = mk[T:B, L:R]

    a = axes_in(xs[0], y, S, S); a.imshow(fr, cmap="gray", vmin=0, vmax=127, interpolation="bilinear", aspect="equal"); a.set_xticks([]); a.set_yticks([])
    b = axes_in(xs[1], y, S, S); b.imshow(imc, cmap="gray", vmin=0, vmax=255, interpolation="bilinear", aspect="equal"); b.set_xticks([]); b.set_yticks([])
    c = axes_in(xs[2], y, S, S); c.imshow(imc, cmap="gray", vmin=0, vmax=255, interpolation="bilinear", aspect="equal"); c.set_xticks([]); c.set_yticks([])
    c.contour(mkc.astype(float), levels=[0.5], colors=[YELLOW], linewidths=0.9, linestyles="solid")
    for ax in (a, b, c):
        for sp in ax.spines.values(): sp.set_linewidth(0.5); sp.set_color("#666666")
    yc = y + S / 2
    fig.text((ML + LABW - 0.12) / FW, (yc + 0.13) / FH, f"FractalDB\nclass {cls}", ha="right", va="center", fontsize=8.5, color=TXT, linespacing=1.25)
    fig.text((ML + LABW - 0.12) / FW, (yc - 0.17) / FH, f"BUSI\n{case}", ha="right", va="center", fontsize=8.5, color=TXT, linespacing=1.25)
    record_rows.append(dict(row=r + 1, fractal=dict(candidate=fl, class_id=cls, file=ff, sha256=sha(DATA / ff), size_px=[int(fr.shape[1]), int(fr.shape[0])], crop="none (full image)",
                                                   display="linear window 0..127 -> black..white"),
                            busi=dict(candidate=bl, case_id=case, image=bf, mask=mf, sha256_image=sha(DATA / bf), sha256_mask=sha(DATA / mf),
                                      image_size_wh=[int(im.shape[1]), int(im.shape[0])], crop_xyxy_exclusive=dict(left=L, top=T, right=R, bottom=B),
                                      crop_rule=cr, same_crop_for_b_and_c=True)))

pdf = OUT / "Fig_2_3_FractalDB_BUSI_Comparison_v1.pdf"; png = OUT / "Fig_2_3_FractalDB_BUSI_Comparison_v1.png"
fig.savefig(pdf, dpi=600, facecolor="white"); fig.savefig(png, dpi=600, facecolor="white")
Image.open(png).convert("RGB").save(png, dpi=(600, 600), optimize=True)
json.dump(dict(rows=record_rows, figure_size_in=[round(FW, 3), round(FH, 3)], panel_side_in=S), open(OUT / "_layout_record.json", "w"), indent=1)
print("saved", pdf.name, png.name, [round(FW, 3), round(FH, 3)])
for rr in record_rows: print(rr["busi"]["case_id"], rr["busi"]["crop_xyxy_exclusive"], rr["busi"]["crop_rule"]["mask_bbox_xyxy_exclusive"])
