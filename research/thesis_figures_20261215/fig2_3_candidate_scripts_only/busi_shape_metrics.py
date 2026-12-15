#!/usr/bin/env python3
"""Shape metrics of BUSI training-split malignant GT masks (no model predictions, no per-case scores).
Reads only files listed in hakusan_evidence/busi_train_malignant_list.txt (training split, class malignant) copied to busi_all_train_malignant/."""
import csv, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent
rows = [r for r in csv.DictReader(open(ROOT/"hakusan_evidence/proto/clean_manifest.csv")) if r["class_name"]=="malignant" and r["split"]=="train"]
out = []
for r in rows:
    mp = ROOT/"busi_all_train_malignant"/Path(r["mask_relpaths"]).name
    m = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1: continue
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c); per = cv2.arcLength(c, True)
    hull = cv2.convexHull(c); harea = cv2.contourArea(hull); hper = cv2.arcLength(hull, True)
    sol = area / harea if harea else 1
    hi = cv2.convexHull(c, returnPoints=False)
    try: d = cv2.convexityDefects(c, hi); depths = (d.reshape(-1,4)[:,3]/256.0) if d is not None else np.array([0.0])
    except cv2.error: depths = np.array([0])
    H, W = m.shape
    eq = np.sqrt(4*area/np.pi)
    out.append(dict(sample_id=r["sample_id"], group_id=r["group_id"], H=H, W=W, area_frac=area/(H*W), solidity=sol, p2a=per**2/(4*np.pi*area) if area else 0,
        convexity=hper/per if per else 1, n_defects_gt3px=int((depths>3).sum()), max_defect_over_eqdiam=float(depths.max()/eq) if eq else 0, mask_count=int(r["mask_count"]), dup=int(r["duplicate_count"])))
json.dump(out, open(ROOT/"busi/busi_shape_metrics.json","w"), indent=1)
a = np.array([[o["solidity"], o["p2a"], o["n_defects_gt3px"], o["max_defect_over_eqdiam"]] for o in out])
# rank-based irregularity score: low solidity, high p2a, many defects, deep defect
rk = lambda x: np.argsort(np.argsort(x))/len(x)
score = (rk(-a[:,0]) + rk(a[:,1]) + rk(a[:,2]) + rk(a[:,3]))/4
for o, s in zip(out, score): o["irregularity_rank_score"] = float(s)
json.dump(out, open(ROOT/"busi/busi_shape_metrics.json","w"), indent=1)
srt = sorted(out, key=lambda o: -o["irregularity_rank_score"])
for o in srt[:45]: print(o["sample_id"], f'{o["W"]}x{o["H"]}', f'sol={o["solidity"]:.2f} p2a={o["p2a"]:.1f} nd={o["n_defects_gt3px"]} md={o["max_defect_over_eqdiam"]:.2f} af={o["area_frac"]:.3f} score={o["irregularity_rank_score"]:.2f}')
print(len(out))
