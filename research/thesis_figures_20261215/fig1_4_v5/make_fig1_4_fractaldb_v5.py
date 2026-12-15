#!/usr/bin/env python3
"""Figure 1.4 - Fractal image generation and encoder pre-training (simplified for Chapter 1, Introduction).
v5 = simplified v4 (see fig1_4_v5_source_record.json, v5_changelog).

(a) Fractal Image Generation: one formula x_{t+1} = A_i x_t + b_i and a short symbol key.
(b) FractalDB Examples: real FractalDB-1k PNGs (362x362), members of the B_sub300 subset (seed 42) used for our pre-training,
    3 classes x 3 samples, listed in data_fig1_4_v5/manifest.json. Pixels are not edited; the only display operation is a
    linear display window (0..127 -> black..white), because the official PNGs store fractal dots with value 127 on a 0 background.
(c) Encoder Pre-training: Fractal Images -> VMamba Encoder -> Classification Head.

Usage: python make_fig1_4_fractaldb_v5.py [--data DIR] [--out DIR] [--raw]
"""
import argparse, json, hashlib, datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data_fig1_4_v5"))
ap.add_argument("--out", default=str(HERE))
ap.add_argument("--raw", action="store_true", help="show stored pixel values (127 -> mid-gray) instead of the 0..127 display window")
args = ap.parse_args()
DATA, OUT = Path(args.data), Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
man = json.load(open(DATA / "manifest.json"))

NAVY, BLUEBOX, BLUEEDGE, ARROW, TXT = "#16334c", "#DCE9F7", "#5B84B1", "#2F4B66", "#111111"
FW, FH = 8.9, 3.45
fig = plt.figure(figsize=(FW, FH), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")

def box(x, y, w, h, fc=BLUEBOX, ec=BLUEEDGE, lw=1.0, ls="solid", r=0.07, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def arrow(p0, p1, lw=1.6, ms=13, color=ARROW):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=3))
def T(x, y, s, fs=10, **k):
    k.setdefault("ha", "center"); k.setdefault("va", "center"); k.setdefault("color", TXT)
    return ax.text(x, y, s, fontsize=fs, zorder=5, **k)

TOP = FH - 0.22
XA, WA = 0.08, 2.55
XB = 2.98
XC, WC = 6.78, 1.98

# ---------------- panel titles ----------------
for x, s in [(XA, "(a) Fractal Image Generation"), (XB, "(b) FractalDB Examples"), (XC - 0.05, "(c) Encoder Pre-training")]:
    T(x, TOP, s, fs=11, fontweight="bold", color=NAVY, ha="left")

# ---------------- (b) fractal images (drawn first so the geometry is known) ----------------
classes = man["classes"]; ncol = len(classes[0]["files"]); nrow = len(classes)
IMG, GAP = 0.86, 0.07
LABW = 0.62
x0 = XB + LABW
ybot = 0.18
ytop = ybot + nrow * IMG + (nrow - 1) * GAP
for r, cl in enumerate(classes):
    y = ytop - (r + 1) * IMG - r * GAP
    T(XB + LABW - 0.08, y + IMG / 2, "Class %d" % (r + 1), fs=9.5, ha="right")
    for c, fn in enumerate(cl["files"]):
        a = np.asarray(Image.open(DATA / cl["class_dir"] / fn).convert("L"))
        iax = fig.add_axes([(x0 + c * (IMG + GAP)) / FW, y / FH, IMG / FW, IMG / FH]); iax.axis("off")
        iax.imshow(a, cmap="gray", vmin=0, vmax=255 if args.raw else 127, interpolation="bilinear", aspect="auto")
xr = x0 + ncol * IMG + (ncol - 1) * GAP
ax.set_xlim(0, FW); ax.set_ylim(0, FH)
grid_cy = (ytop + ybot) / 2

# ---------------- (a) fractal image generation: one formula + symbol key ----------------
fh_box = 0.72
key_h = 1.30
gap_fk = 0.16
total = fh_box + gap_fk + key_h
top_a = grid_cy + total / 2
box(XA, top_a - fh_box, WA, fh_box)
T(XA + WA / 2, top_a - fh_box / 2, r"$\mathbf{x}_{t+1}=\mathbf{A}_i\,\mathbf{x}_t+\mathbf{b}_i$", fs=14)
key_top = top_a - fh_box - gap_fk
key = [(r"$\mathbf{x}_t$", "current point"),
       (r"$\mathbf{A}_i$", "linear transformation matrix"),
       (r"$\mathbf{b}_i$", "translation vector"),
       (r"$\mathbf{x}_{t+1}$", "generated new point")]
kx_sym = XA + 0.42          # right edge of the symbols (right aligned)
kx_col = XA + 0.58          # colon
kx_txt = XA + 0.74          # left edge of the descriptions
step = key_h / len(key)
for j, (sym, desc) in enumerate(key):
    yy = key_top - (j + 0.5) * step
    T(kx_sym, yy, sym, fs=11, ha="right")
    T(kx_col, yy, ":", fs=10.5)
    T(kx_txt, yy, desc, fs=10.5, ha="left")

# ---------------- (c) encoder pre-training: three boxes, centred on the image grid ----------------
labels = ["Fractal Images", "VMamba Encoder", "Classification Head"]
bh, gp = 0.38, 0.22
cx = XC + WC / 2 - 0.03
stack_h = len(labels) * bh + (len(labels) - 1) * gp
top_c = grid_cy + stack_h / 2
ys = []
for k, s in enumerate(labels):
    y = top_c - bh - k * (bh + gp); ys.append(y)
    box(XC, y, WC - 0.06, bh)
    T(cx, y + bh / 2, s, fs=9.8)
    if k < len(labels) - 1: arrow((cx, y - 0.03), (cx, y - gp + 0.03))

# ---------------- simple arrows between panels ----------------
arrow((XA + WA + 0.07, grid_cy), (XB - 0.05, grid_cy), lw=2.2, ms=16)
fi_cy = ys[0] + bh / 2
arrow((xr + 0.10, fi_cy), (XC - 0.03, fi_cy), lw=2.2, ms=16)

tag = "_v5"
pdf = OUT / f"Fig_1_4_FractalDB_Generation{tag}.pdf"; png = OUT / f"Fig_1_4_FractalDB_Generation{tag}.png"
fig.savefig(pdf, facecolor="white", dpi=600)
fig.savefig(png, facecolor="white", dpi=600)
Image.open(png).convert("RGB").save(png, dpi=(600, 600), optimize=True)

# ---------------- verify images against manifest, write source record ----------------
rec_files = []
for cl in classes:
    for fn, sha in zip(cl["files"], cl["sha256"]):
        p = DATA / cl["class_dir"] / fn
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, p
        rec_files.append(f"{cl['class_dir']}/{fn}")
print("images verified against manifest SHA256:", len(rec_files))
rec = dict(man["record"])
rec["figure"] = f"Fig_1_4_FractalDB_Generation{tag}"
rec["created"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
rec["render"] = dict(display_window=("raw 0..255 (127 shown mid-gray)" if args.raw else "linear display window 0..127 -> black..white (stored fractal pixels are 127 on 0); pixels unchanged"),
                     image_size_px=[362, 362], image_size_in_figure_in=IMG, effective_dpi=round(362 / IMG),
                     figure_size_in=[FW, FH], font="DejaVu Sans (mathtext dejavusans), pdf.fonttype 42")
json.dump(rec, open(OUT / "fig1_4_v5_source_record.json", "w"), indent=2, ensure_ascii=False)
print("saved", pdf.name, png.name)
