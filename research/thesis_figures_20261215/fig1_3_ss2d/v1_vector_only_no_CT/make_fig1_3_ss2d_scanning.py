#!/usr/bin/env python3
"""Thesis Figure 1.3 "Four-Directional Selective Scanning in VM-UNet" - pure Matplotlib vector schematic.

2x2 panels, each a 3x3 grid numbered
    1 2 3
    4 5 6
    7 8 9
(a) Horizontal Forward  1->2->3->4->5->6->7->8->9
(b) Vertical Forward    1->4->7->2->5->8->3->6->9
(c) Horizontal Backward 9->8->7->6->5->4->3->2->1
(d) Vertical Backward   9->6->3->8->5->2->7->4->1

Solid arrows  = scanning within the same row (horizontal scans) or column (vertical scans).
Dashed arrows = cross-row / cross-column transitions.
Numbers sit in the upper-left corner of each cell; arrows are routed through the lower / right part of the cells.
Start = green ring around the first number, End = black ring around the last number (+ text label outside the grid).

Every arrow is generated from the sequence list. The script asserts, for every arrow, that it connects
sequence[i] -> sequence[i+1], that its head is on the target side, that solid/dashed matches same-line vs cross,
and that the drawn path keeps a minimum distance from every number. Results: fig1_3_arrow_check.json.

Usage: python make_fig1_3_ss2d_scanning.py [--out OUT_DIR]
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Ellipse

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#16334c"
RED, BLUE = "#8B1A1A", "#0B3D91"          # dark red = horizontal scans, dark blue = vertical scans
CELL_FC, CELL_EC = "#E6E6E6", "#B5B5B5"
START_C, END_C = "#1B8A3A", "#111111"
DASH = (0, (4, 2.5))

def cell_rc(n):
    return (n - 1) // 3, (n - 1) % 3

def center(n):
    r, c = cell_rc(n)
    return np.array([c + 0.5, -(r + 0.5)])

NUM_OFF = np.array([-0.30, 0.30])          # number position relative to the cell centre (upper-left corner)
NUM_CLEAR = 0.19                          # required clearance between an arrow path and a number centre

PANELS = [
    ("a", "Horizontal Forward",  [1, 2, 3, 4, 5, 6, 7, 8, 9], "h"),
    ("b", "Vertical Forward",    [1, 4, 7, 2, 5, 8, 3, 6, 9], "v"),
    ("c", "Horizontal Backward", [9, 8, 7, 6, 5, 4, 3, 2, 1], "h"),
    ("d", "Vertical Backward",   [9, 6, 3, 8, 5, 2, 7, 4, 1], "v"),
]

def build_arrows(seq, kind):
    """All arrows are derived only from consecutive sequence elements."""
    arrows = []
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        ra, ca = cell_rc(a); rb, cb = cell_rc(b)
        same = (ra == rb) if kind == "h" else (ca == cb)
        pa, pb = center(a), center(b)
        u = (pb - pa) / np.linalg.norm(pb - pa)
        if same:
            off = np.array([0.0, -0.15]) if kind == "h" else np.array([0.15, 0.0])
            arrows.append(dict(src=a, dst=b, dashed=False, p0=pa + off + u * 0.30, p1=pb + off - u * 0.30, rad=0.0))
        elif kind == "h":
            # horizontal scan, cross-row transition: gently curved dashed arrow from the source cell to the target cell
            if u[1] < 0:   # (a) 3->4, 6->7 : downwards and to the left
                p0 = pa + np.array([0.0, -0.03]); p1 = pb + np.array([0.05, 0.03]); rad = 0.30
            else:          # (c) 7->6, 4->3 : upwards and to the right
                p0 = pa + np.array([0.0, -0.03]); p1 = pb + np.array([0.05, -0.03]); rad = -0.30
            arrows.append(dict(src=a, dst=b, dashed=True, p0=p0, p1=p1, rad=rad))
        else:
            # vertical scan, cross-column transition
            if u[0] > 0:   # (b) 7->2, 8->3 : upwards and to the right
                p0 = pa + np.array([0.07, 0.0]); p1 = pb + np.array([-0.05, 0.0]); rad = -0.30
            else:          # (d) 3->8, 2->7 : downwards and to the left
                p0 = pa + np.array([-0.05, 0.0]); p1 = pb + np.array([0.07, 0.0]); rad = 0.30
            arrows.append(dict(src=a, dst=b, dashed=True, p0=p0, p1=p1, rad=rad))
    return arrows

def bez(p0, p1, rad, n=200):
    if rad == 0: return np.linspace(p0, p1, n)
    mid = (p0 + p1) / 2; d = p1 - p0; c = mid + rad * np.array([d[1], -d[0]])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1

def check(seq, kind, arrows):
    res = []
    assert len(arrows) == len(seq) - 1 == 8
    assert sorted(seq) == list(range(1, 10))
    for i, ar in enumerate(arrows):
        a, b = seq[i], seq[i + 1]
        ra, ca = cell_rc(a); rb, cb = cell_rc(b)
        same = (ra == rb) if kind == "h" else (ca == cb)
        p0, p1 = ar["p0"], ar["p1"]; pts = bez(p0, p1, ar["rad"])
        ok_cells = (ar["src"], ar["dst"]) == (a, b)
        ok_dir = (np.linalg.norm(p1 - center(b)) < np.linalg.norm(p0 - center(b))) and (np.linalg.norm(p0 - center(a)) < np.linalg.norm(p1 - center(a)))
        ok_dot = float(np.dot(p1 - p0, center(b) - center(a))) > 0
        def inside(p, n, tol=0.02):
            r, c = cell_rc(n)
            return (c - tol <= p[0] <= c + 1 + tol) and (-(r + 1) - tol <= p[1] <= -r + tol)
        ok_ends = inside(p1, b) and inside(p0, a)
        # the arrow head is the last part of the segment: it must be nearer to the target centre than the point just before it
        tangent = p1 - pts[-6]                                   # direction in which the arrow head points
        ok_head = float(np.dot(tangent, center(b) - center(a))) > 0
        ok_style = ar["dashed"] == (not same)
        mind = min(np.linalg.norm(pts - (center(n) + NUM_OFF), axis=1).min() for n in range(1, 10))
        res.append(dict(step=i + 1, arrow=f"{a}->{b}", style="dashed" if ar["dashed"] else "solid", same_row_or_col=bool(same),
                        cells_match=bool(ok_cells), direction_ok=bool(ok_dir and ok_dot and ok_head), ends_in_cells=bool(ok_ends), style_ok=bool(ok_style),
                        min_dist_to_number=round(float(mind), 3), clear_of_numbers=bool(mind >= NUM_CLEAR)))
    return res

# ------------------------------------------------------------------ figure
FW, FH = 9.0, 10.4
fig = plt.figure(figsize=(FW, FH), facecolor="white")
report = {}
origins = {"a": (0.75, 6.85), "b": (5.25, 6.85), "c": (0.75, 2.40), "d": (5.25, 2.40)}   # lower-left corner of the 3x3 grid, inches
GS = 3.0
for key, name, seq, kind in PANELS:
    ox, oy = origins[key]
    ax = fig.add_axes([ox / FW, oy / FH, GS / FW, GS / FH])
    ax.set_xlim(0, 3); ax.set_ylim(-3, 0); ax.set_aspect("equal"); ax.axis("off")
    for n in range(1, 10):
        r, c = cell_rc(n)
        ax.add_patch(Rectangle((c, -(r + 1)), 1, 1, fc=CELL_FC, ec=CELL_EC, lw=0.9, zorder=1))
    col = RED if kind == "h" else BLUE
    arrows = build_arrows(seq, kind)
    report[key] = dict(name=name, sequence=seq, checks=check(seq, kind, arrows))
    for ar in arrows:
        ax.add_patch(FancyArrowPatch(tuple(ar["p0"]), tuple(ar["p1"]), arrowstyle="-|>", mutation_scale=15, lw=1.8 if not ar["dashed"] else 1.6,
                                     ls=DASH if ar["dashed"] else "solid", color=col, connectionstyle=f"arc3,rad={ar['rad']}", shrinkA=0, shrinkB=0, zorder=3))
    for n in range(1, 10):
        p = center(n) + NUM_OFF
        ax.text(p[0], p[1], str(n), ha="center", va="center", fontsize=14, color="#333333", zorder=5)
    for n, cc in [(seq[0], START_C), (seq[-1], END_C)]:
        p = center(n) + NUM_OFF
        ax.add_patch(Ellipse(tuple(p), 0.34, 0.34, fill=False, ec=cc, lw=1.8, zorder=4))
    def label_pos(n):
        r, c = cell_rc(n)
        return (c + 0.20, 0.08, "bottom") if r == 0 else (c + 0.20, -3.08, "top")
    ps = label_pos(seq[0]); pe = label_pos(seq[-1])
    ax.text(ps[0], ps[1], "Start", ha="center", va=ps[2], fontsize=10.5, fontweight="bold", color=START_C, clip_on=False)
    ax.text(pe[0], pe[1], "End", ha="center", va=pe[2], fontsize=10.5, fontweight="bold", color=END_C, clip_on=False)
    fig.text((ox - 0.05) / FW, (oy + GS + 0.42) / FH, f"({key}) {name}", ha="left", va="center", fontsize=13, fontweight="bold", color=NAVY)
    fig.text((ox + GS / 2) / FW, (oy - 0.55) / FH, "Sequence: " + " \u2192 ".join(map(str, seq)), ha="center", va="center", fontsize=10.5, color=NAVY)

# ------------------------------------------------------------------ legend
def legend_arrow(x, y, color, dashed):
    fig.add_artist(FancyArrowPatch((x / FW, y / FH), ((x + 0.55) / FW, y / FH), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                                   lw=1.8 if not dashed else 1.6, ls=DASH if dashed else "solid", color=color))

rows_y = [1.15, 0.75, 0.35]
legend_arrow(0.45, rows_y[0], RED, False);  fig.text(1.12 / FW, rows_y[0] / FH, "Horizontal scan (same row)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(0.45, rows_y[1], RED, True);   fig.text(1.12 / FW, rows_y[1] / FH, "Horizontal transition (cross-row)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(4.85, rows_y[0], BLUE, False); fig.text(5.52 / FW, rows_y[0] / FH, "Vertical scan (same column)", ha="left", va="center", fontsize=11, color=NAVY)
legend_arrow(4.85, rows_y[1], BLUE, True);  fig.text(5.52 / FW, rows_y[1] / FH, "Vertical transition (cross-column)", ha="left", va="center", fontsize=11, color=NAVY)
for x, cc, lab in [(0.56, START_C, "Start"), (1.75, END_C, "End")]:
    fig.add_artist(Ellipse((x / FW, rows_y[2] / FH), 0.22 / FW, 0.22 / FH, transform=fig.transFigure, fill=False, ec=cc, lw=1.8))
    fig.text((x + 0.22) / FW, rows_y[2] / FH, lab, ha="left", va="center", fontsize=11, color=NAVY)

fig.savefig(OUT / "Fig_1_3_SS2D_Scanning.pdf", facecolor="white")
fig.savefig(OUT / "Fig_1_3_SS2D_Scanning.png", dpi=600, facecolor="white")
from PIL import Image
Image.open(OUT / "Fig_1_3_SS2D_Scanning.png").convert("RGB").save(OUT / "Fig_1_3_SS2D_Scanning.png", dpi=(600, 600), optimize=True)
json.dump(report, open(OUT / "fig1_3_arrow_check.json", "w"), indent=1)
allok = True
for k, p in report.items():
    ok = all(c["cells_match"] and c["direction_ok"] and c["style_ok"] and c["ends_in_cells"] and c["clear_of_numbers"] for c in p["checks"])
    allok &= ok
    print(k, p["name"], "arrows", len(p["checks"]), "all ok:", ok, "| dashed:", [c["arrow"] for c in p["checks"] if c["style"] == "dashed"],
          "| min dist to number:", min(c["min_dist_to_number"] for c in p["checks"]))
    for c in p["checks"]:
        if not (c["cells_match"] and c["direction_ok"] and c["style_ok"] and c["ends_in_cells"] and c["clear_of_numbers"]): print("    FAIL", c)
print("ALL OK" if allok else "CHECK FAILED")
