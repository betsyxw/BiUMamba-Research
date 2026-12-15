#!/usr/bin/env python3
"""Thesis Figure 1.3 Version 2 "Four-Directional Selective Scanning in VM-UNet" - Matplotlib vector schematic on the Synapse CT background.

Background: Synapse case0007 slice 98 (the CT used in Fig. 1.1 v2), grayscale, same windowing (npz values are already 0..1)
and same orientation (array.T = radiological view). No ground-truth mask. Display only: the CT is blended toward white
(alpha CT_ALPHA) so numbers and arrows stay legible. Pixels are not otherwise changed.

2x2 panels, each the same CT divided by thin lines into a 3x3 spatial grid numbered
    1 2 3
    4 5 6
    7 8 9
(a) Horizontal Forward  1->2->3->4->5->6->7->8->9
(b) Vertical Forward    1->4->7->2->5->8->3->6->9
(c) Horizontal Backward 9->8->7->6->5->4->3->2->1
(d) Vertical Backward   9->6->3->8->5->2->7->4->1
The scanning path is a continuous polyline through the cell-centre dots. Solid arrows = steps within the same row/column,
dashed arrows = cross-row / cross-column transitions. Start = green filled dot, End = black filled dot (centre of first/last cell).

Every arrow is generated from the sequence list; the script asserts arrow i connects sequence[i] -> sequence[i+1], the head
direction, solid/dashed style, and clearance from the numbers. Results: fig1_3_v2_arrow_check.json.

Usage: python make_fig1_3_ss2d_scanning_v2.py [--ct PATH_TO_NPZ] [--out OUT_DIR]
Default CT: ../../fig1_1_modalities_v2_20261214/data/case0007_slice098.npz relative to this script, else ./case0007_slice098.npz
"""
import argparse, hashlib, json, datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from PIL import Image

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

HERE = Path(__file__).resolve().parent
def default_ct():
    for p in [HERE / "case0007_slice098.npz", HERE / "data" / "case0007_slice098.npz", HERE.parent.parent / "fig1_1_modalities_v2_20261214" / "data" / "case0007_slice098.npz"]:
        if p.exists(): return str(p)
    return str(HERE / "case0007_slice098.npz")
ap = argparse.ArgumentParser()
ap.add_argument("--ct", default=default_ct())
ap.add_argument("--out", default=str(HERE))
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#16334c"
RED, BLUE = "#8B1A1A", "#0B3D91"
START_C, END_C = "#1B8A3A", "#111111"
GRID_C = "#6b6b6b"
CT_ALPHA = 0.42            # CT opacity; 1 - CT_ALPHA is the white blend
DASH = (0, (4, 2.5))

# ---------------- CT background ----------------
CT = Path(args.ct)
z = np.load(CT)
img = z["image"].astype(np.float32).T                 # radiological view, as in Fig. 1.1 v2
img = np.clip(img, 0, 1)
bg = 1.0 - CT_ALPHA * (1.0 - img)                     # blend toward white
N_PX = bg.shape[0]

def cell_rc(n): return (n - 1) // 3, (n - 1) % 3
def center(n):
    r, c = cell_rc(n); return np.array([c + 0.5, -(r + 0.5)])

PANELS = [
    ("a", "Horizontal Forward",  [1, 2, 3, 4, 5, 6, 7, 8, 9], "h"),
    ("b", "Vertical Forward",    [1, 4, 7, 2, 5, 8, 3, 6, 9], "v"),
    ("c", "Horizontal Backward", [9, 8, 7, 6, 5, 4, 3, 2, 1], "h"),
    ("d", "Vertical Backward",   [9, 6, 3, 8, 5, 2, 7, 4, 1], "v"),
]

DOT_GAP = 0.085        # arrows start/stop this far from the centre dots
NUM_BOX = dict(x0=0.05, x1=0.27, y0=0.05, y1=0.27)   # number box in the upper-left corner of a cell, offsets from the cell's top-left corner
HEAD_CLEAR = 0.30      # a dashed line passing behind a number box must keep this distance from its head and tail
NUM_CLEAR = 0.03       # required gap between an arrow path and a number box

def build_arrows(seq, kind):
    arrows = []
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        ra, ca = cell_rc(a); rb, cb = cell_rc(b)
        same = (ra == rb) if kind == "h" else (ca == cb)
        pa, pb = center(a), center(b)
        u = (pb - pa) / np.linalg.norm(pb - pa)
        rad = 0.0      # straight arrows: dashed cross-row/column transitions run straight from centre dot to centre dot;
                       # where a dashed line crosses an upper-left number box, the opaque white box is drawn on top of it
        arrows.append(dict(src=a, dst=b, dashed=not same, p0=pa + u * DOT_GAP, p1=pb - u * DOT_GAP, rad=rad))
    return arrows

def box_dist(p, n):
    """distance from point p to the number box of cell n (0 if inside)."""
    r, c = cell_rc(n)
    x0, x1 = c + NUM_BOX["x0"], c + NUM_BOX["x1"]
    y1, y0 = -r - NUM_BOX["y0"], -r - NUM_BOX["y1"]      # top edge, bottom edge
    dx = max(x0 - p[0], 0, p[0] - x1); dy = max(y0 - p[1], 0, p[1] - y1)
    return float(np.hypot(dx, dy))

def bez(p0, p1, rad, n=200):
    if rad == 0: return np.linspace(p0, p1, n)
    mid = (p0 + p1) / 2; d = p1 - p0; c = mid + rad * np.array([d[1], -d[0]])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1

def check(seq, kind, arrows):
    res = []
    assert len(arrows) == len(seq) - 1 == 8 and sorted(seq) == list(range(1, 10))
    for i, ar in enumerate(arrows):
        a, b = seq[i], seq[i + 1]
        ra, ca = cell_rc(a); rb, cb = cell_rc(b)
        same = (ra == rb) if kind == "h" else (ca == cb)
        p0, p1 = ar["p0"], ar["p1"]; pts = bez(p0, p1, ar["rad"])
        ok_cells = (ar["src"], ar["dst"]) == (a, b)
        ok_dir = (np.linalg.norm(p1 - center(b)) < np.linalg.norm(p0 - center(b))) and (np.linalg.norm(p0 - center(a)) < np.linalg.norm(p1 - center(a)))
        tangent = p1 - pts[-6]
        ok_dot = float(np.dot(tangent, center(b) - center(a))) > 0   # direction the arrow head points
        ok_style = ar["dashed"] == (not same)
        mind = min(box_dist(p, n) for p in pts for n in range(1, 10))
        crossed = sorted({n for p in pts for n in range(1, 10) if box_dist(p, n) == 0})
        hid = [p for p in pts if any(box_dist(p, n) == 0 for n in range(1, 10))]
        # number boxes are opaque white and drawn above the arrows (zorder 8 > 4), so a line may pass behind a box
        # only if the arrow head and tail ends stay well clear of every box (head/tail clearance >= HEAD_CLEAR)
        d_head = min((float(np.linalg.norm(p - p1)) for p in hid), default=9.0)
        d_tail = min((float(np.linalg.norm(p - p0)) for p in hid), default=9.0)
        if mind >= NUM_CLEAR:
            clear = True
        else:
            clear = bool(ar["dashed"] and ar["rad"] == 0 and d_head >= HEAD_CLEAR and d_tail >= HEAD_CLEAR)
        res.append(dict(step=i + 1, arrow=f"{a}->{b}", style="dashed" if ar["dashed"] else "solid", same_row_or_col=bool(same),
                        cells_match=bool(ok_cells), direction_ok=bool(ok_dir and ok_dot), style_ok=bool(ok_style),
                        min_dist_to_number_box=round(float(mind), 3), number_boxes_passed_behind=crossed,
                        hidden_segment_dist_to_head=round(d_head, 3) if hid else None, hidden_segment_dist_to_tail=round(d_tail, 3) if hid else None,
                        numbers_not_covered=clear))
    # continuity: consecutive arrows share the centre dot of the intermediate cell (path is continuous through the dots)
    return res

# ---------------- figure ----------------
FW, FH = 9.0, 9.9
fig = plt.figure(figsize=(FW, FH), facecolor="white")
report = {}
GS = 3.25
origins = {"a": (0.62, 6.25), "b": (5.12, 6.25), "c": (0.62, 1.95), "d": (5.12, 1.95)}
for key, name, seq, kind in PANELS:
    ox, oy = origins[key]
    ax = fig.add_axes([ox / FW, oy / FH, GS / FW, GS / FH])
    ax.set_xlim(0, 3); ax.set_ylim(-3, 0); ax.set_aspect("equal"); ax.axis("off")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.imshow(bg, cmap="gray", vmin=0, vmax=1, extent=(0, 3, -3, 0), interpolation="bilinear", zorder=0)
    for k in (1, 2):
        ax.plot([k, k], [0, -3], color=GRID_C, lw=0.7, zorder=2)
        ax.plot([0, 3], [-k, -k], color=GRID_C, lw=0.7, zorder=2)
    ax.add_patch(plt.Rectangle((0, -3), 3, 3, fill=False, ec=GRID_C, lw=0.7, zorder=2))
    col = RED if kind == "h" else BLUE
    arrows = build_arrows(seq, kind)
    report[key] = dict(name=name, sequence=seq, checks=check(seq, kind, arrows))
    for ar in arrows:
        ax.add_patch(FancyArrowPatch(tuple(ar["p0"]), tuple(ar["p1"]), arrowstyle="-|>", mutation_scale=15, lw=1.9 if not ar["dashed"] else 1.7,
                                     ls=DASH if ar["dashed"] else "solid", color=col, connectionstyle=f"arc3,rad={ar['rad']}", shrinkA=0, shrinkB=0, zorder=4))
    # centre dots
    for n in range(1, 10):
        p = center(n)
        ax.add_patch(Circle(tuple(p), 0.045, fc="#444444", ec="white", lw=0.6, zorder=5))
    for n, cc in [(seq[0], START_C), (seq[-1], END_C)]:
        ax.add_patch(Circle(tuple(center(n)), 0.085, fc=cc, ec="white", lw=0.9, zorder=6))
    # numbers in white rounded boxes
    for n in range(1, 10):
        r, c = cell_rc(n)
        ax.add_patch(FancyBboxPatch((c + NUM_BOX["x0"], -r - NUM_BOX["y1"]), NUM_BOX["x1"] - NUM_BOX["x0"], NUM_BOX["y1"] - NUM_BOX["y0"],
                                    boxstyle="round,pad=0.0,rounding_size=0.05", fc="white", ec="#bdbdbd", lw=0.5, alpha=1.0, zorder=8))   # opaque, above arrows
        ax.text(c + (NUM_BOX["x0"] + NUM_BOX["x1"]) / 2, -r - (NUM_BOX["y0"] + NUM_BOX["y1"]) / 2, str(n), ha="center", va="center", fontsize=12.5, color="#222222", zorder=9)
    fig.text((ox - 0.02) / FW, (oy + GS + 0.25) / FH, f"({key}) {name}", ha="left", va="center", fontsize=13, fontweight="bold", color=NAVY)
    fig.text((ox + GS / 2) / FW, (oy - 0.30) / FH, "Sequence: " + " \u2192 ".join(map(str, seq)), ha="center", va="center", fontsize=10.5, color=NAVY)

# ---------------- legend ----------------
def legend_arrow(x, y, color, dashed):
    fig.add_artist(FancyArrowPatch((x / FW, y / FH), ((x + 0.55) / FW, y / FH), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                                   lw=1.9 if not dashed else 1.7, ls=DASH if dashed else "solid", color=color))
def legend_dot(x, y, color, r=0.085):
    fig.add_artist(Ellipse_ := None) if False else None
    from matplotlib.patches import Ellipse
    fig.add_artist(Ellipse((x / FW, y / FH), 2 * r / FW, 2 * r / FH, transform=fig.transFigure, fc=color, ec="white", lw=0.8))
rows_y = [0.92, 0.56]
legend_arrow(0.45, rows_y[0], RED, False);  fig.text(1.12 / FW, rows_y[0] / FH, "Horizontal scan (same row)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(0.45, rows_y[1], RED, True);   fig.text(1.12 / FW, rows_y[1] / FH, "Horizontal transition (cross-row)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(4.75, rows_y[0], BLUE, False); fig.text(5.42 / FW, rows_y[0] / FH, "Vertical scan (same column)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(4.75, rows_y[1], BLUE, True);  fig.text(5.42 / FW, rows_y[1] / FH, "Vertical transition (cross-column)", ha="left", va="center", fontsize=11, color=NAVY)
legend_dot(8.22, rows_y[0], START_C); fig.text(8.39 / FW, rows_y[0] / FH, "Start", ha="left", va="center", fontsize=11, color=NAVY)
legend_dot(8.22, rows_y[1], END_C);   fig.text(8.39 / FW, rows_y[1] / FH, "End", ha="left", va="center", fontsize=11, color=NAVY)

fig.savefig(OUT / "Fig_1_3_SS2D_Scanning_v2.pdf", facecolor="white", dpi=500)
fig.savefig(OUT / "Fig_1_3_SS2D_Scanning_v2.png", dpi=600, facecolor="white")
Image.open(OUT / "Fig_1_3_SS2D_Scanning_v2.png").convert("RGB").save(OUT / "Fig_1_3_SS2D_Scanning_v2.png", dpi=(600, 600), optimize=True)

json.dump(report, open(OUT / "fig1_3_v2_arrow_check.json", "w"), indent=1)
allok = True
for k, p in report.items():
    ok = all(c["cells_match"] and c["direction_ok"] and c["style_ok"] and c["numbers_not_covered"] for c in p["checks"])
    allok &= ok
    print(k, p["name"], "arrows", len(p["checks"]), "all ok:", ok, "| dashed:", [c["arrow"] for c in p["checks"] if c["style"] == "dashed"],
          "| min dist to number box:", min(c["min_dist_to_number_box"] for c in p["checks"]))
    for c in p["checks"]:
        if not (c["cells_match"] and c["direction_ok"] and c["style_ok"] and c["numbers_not_covered"]): print("    FAIL", c)
print("ALL OK" if allok else "CHECK FAILED")
rec = dict(figure="Fig_1_3_SS2D_Scanning_v2", created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           background=dict(dataset="Synapse (TransUNet-style train_npz), same slice as Fig. 1.1 v2", case="case0007", slice_index=98, file=CT.name,
                           sha256=hashlib.sha256(CT.read_bytes()).hexdigest(), orientation="array.T = radiological axial view (as Fig. 1.1 v2)",
                           windowing="npz values already in [0,1] (standard window), unchanged", gt_mask_used=False,
                           display=f"blended toward white: displayed = 1 - {CT_ALPHA} * (1 - image); no other pixel change"),
           sequences={k: p["sequence"] for k, p in report.items()},
           colors=dict(horizontal=RED, vertical=BLUE, start=START_C, end=END_C), ct_alpha=CT_ALPHA,
           all_arrow_checks_passed=bool(allok))
json.dump(rec, open(OUT / "fig1_3_v2_case_record.json", "w"), indent=2, ensure_ascii=False)
