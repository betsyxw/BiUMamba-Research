import json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent/"fractal"
ids = sys.argv[2].split(","); name = sys.argv[1]
S = 150; cols = 8; cells = []
for c in ids:
    fs = sorted(p for p in (ROOT/"screen/all"/c).glob("*.png") if not p.name.startswith("."))
    if not fs: continue
    a = cv2.imread(str(fs[0]), cv2.IMREAD_GRAYSCALE); a = np.clip(a.astype(int)*2, 0, 255).astype(np.uint8)
    a = cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA); cell = np.full((S+14, S+4), 255, np.uint8); cell[14:, :S] = a
    cv2.putText(cell, c, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1, cv2.LINE_AA); cells.append(cell)
rows = (len(cells)+cols-1)//cols; sh = np.full((rows*(S+14), cols*(S+4)), 255, np.uint8)
for i, c in enumerate(cells):
    r, k = divmod(i, cols); sh[r*(S+14):(r+1)*(S+14), k*(S+4):(k+1)*(S+4)] = c
cv2.imwrite(str(ROOT/name), sh); print(sh.shape)
