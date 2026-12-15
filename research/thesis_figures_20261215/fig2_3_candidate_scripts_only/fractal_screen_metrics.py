#!/usr/bin/env python3
"""Screen FractalDB-1k B_sub300 classes (one subset image per class: weight 00, flip0, first in sorted subset) with simple image metrics.
Metrics on the binary ink mask (pixel>0): ink fraction, closed-mask solidity, perimeter^2/(4 pi A), radial spread, angular coverage (radial/spiky look)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent/"fractal"
res = []
for d in sorted(p for p in (ROOT/"screen/all").iterdir() if not p.name.startswith(".")):
    fs = sorted(p for p in d.glob("*.png") if not p.name.startswith("."))
    if not fs: continue
    f = fs[0]; a = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    ink = (a > 0).astype(np.uint8); H, W = ink.shape
    cl = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cl = cv2.medianBlur(cl*255, 5) > 0; cl = cl.astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cl)
    if n <= 1: continue
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cnts, key=cv2.contourArea)
    A = cv2.contourArea(c); P = cv2.arcLength(c, True); hull = cv2.convexHull(c); HA = cv2.contourArea(hull)
    if A < 500: continue
    ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean()
    pts = c[:, 0, :].astype(float); r = np.hypot(pts[:,0]-cx, pts[:,1]-cy); ang = np.arctan2(pts[:,1]-cy, pts[:,0]-cx)
    bins = np.digitize(ang, np.linspace(-np.pi, np.pi, 25)); 
    rb = np.array([r[bins == b].max() if (bins == b).any() else 0 for b in range(1, 25)])
    res.append(dict(cls=d.name, file=f.name, ink_frac=float(ink.mean()), area_frac=float(A/(H*W)), solidity=float(A/HA), p2a=float(P**2/(4*np.pi*A)),
        ink_in_mask=float(ink[m>0].mean()), radial_cv=float(r.std()/r.mean()), ang_cov=float((rb > 0.35*rb.max()).mean()), rb_cv=float(rb.std()/rb.mean())))
json.dump(res, open(ROOT/"screen_metrics.json", "w"), indent=0)
print(len(res))
