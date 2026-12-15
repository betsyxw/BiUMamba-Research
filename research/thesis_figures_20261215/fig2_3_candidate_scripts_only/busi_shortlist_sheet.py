#!/usr/bin/env python3
"""Screening sheets (working material, not the final candidate sheet): top-N by shape score. Each cell: original | original with yellow GT contour (overlay only for viewing)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent
met = sorted(json.load(open(ROOT/"busi/busi_shape_metrics.json")), key=lambda o: -o["irregularity_rank_score"])
lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
S = 230
cells = []
for o in met[lo:hi]:
    n = o["sample_id"]; d = ROOT/"busi_all_train_malignant"
    im = cv2.imread(str(d/f"{n}.png"), cv2.IMREAD_COLOR); mk = cv2.imread(str(d/f"{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
    ov = im.copy(); cs,_ = cv2.findContours((mk>127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0,255,255), 2)
    sc = S/ max(im.shape[:2]); r = lambda x: cv2.resize(x, (int(x.shape[1]*sc), int(x.shape[0]*sc)), interpolation=cv2.INTER_AREA)
    a, b = r(im), r(ov)
    cell = np.full((S+18, 2*S+6, 3), 255, np.uint8); cell[18:18+a.shape[0], :a.shape[1]] = a; cell[18:18+b.shape[0], S+6:S+6+b.shape[1]] = b
    cv2.putText(cell, n.replace("malignant ","M"), (2,13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA); cells.append(cell)
cols = 3; rows = (len(cells)+cols-1)//cols
sheet = np.full((rows*(S+18), cols*(2*S+6)+ (cols-1)*8, 3), 255, np.uint8)
for i, c in enumerate(cells):
    rr, cc = divmod(i, cols); sheet[rr*(S+18):(rr+1)*(S+18), cc*(2*S+14):cc*(2*S+14)+c.shape[1]] = c
cv2.imwrite(str(ROOT/f"busi/{name}"), sheet); print(sheet.shape)
