#!/usr/bin/env python3
"""Read-only CPU data check for data100/a1a2 (FDB-100 a1a2). Writes only into OUT. No GPU."""
import sys, os, json, hashlib, time
from pathlib import Path
import numpy as np
from PIL import Image
os.nice(10)
ROOT = Path("/home/s2530007/BiUMamba/us_fractaldb100_a1a2_300ep_20261129/data100/a1a2")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 30     # images per class for pixel stats
NH = int(sys.argv[3]) if len(sys.argv) > 3 else 100    # images per class for sha256
classes = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
print("n classes", len(classes), classes[:3], classes[-3:])
res = {"classes": len(classes), "class_to_idx_first_last": [classes[0], classes[-1]],
       "sorted_ok": classes == [f"c{i:03d}" for i in range(100)]}
counts = {}; sha = {}; dup_within = {}; sizes = {}
t0 = time.time()
for c in classes:
    files = sorted((ROOT / c).glob("*.png")); counts[c] = len(files)
    hs = []
    for f in files[:NH]:
        hs.append(hashlib.sha256(f.read_bytes()).hexdigest())
    sha[c] = hs; dup_within[c] = len(hs) - len(set(hs))
print("hash time", time.time() - t0)
allh = [h for c in classes for h in sha[c]]
res["counts_min_max"] = [min(counts.values()), max(counts.values())]
res["n_hashed"] = len(allh); res["n_unique_hashes"] = len(set(allh))
res["dup_within_class_total"] = sum(dup_within.values())
# per-image pixel stats on evenly spaced sample
rows = []; imgs32 = []; labels = []
for ci, c in enumerate(classes):
    files = sorted((ROOT / c).glob("*.png"))
    idx = np.linspace(0, len(files) - 1, NS).astype(int)
    for j in idx:
        im = Image.open(files[j]); sizes[(im.size, im.mode)] = sizes.get((im.size, im.mode), 0) + 1
        a = np.asarray(im, dtype=np.float32) / 255.0
        rows.append((ci, int(j), a.mean(), a.std(), np.percentile(a, 5), np.percentile(a, 95), a.min(), a.max()))
        imgs32.append(np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32) / 255.0); labels.append(ci)
R = np.array(rows); y = R[:, 0].astype(int)
res["size_mode_counts"] = {f"{k[0]}-{k[1]}": v for k, v in sizes.items()}
res["pixel_mean_overall"] = float(R[:, 2].mean()); res["pixel_std_overall_mean"] = float(R[:, 3].mean())
res["global_min_max"] = [float(R[:, 6].min()), float(R[:, 7].max())]
def between_within(v):
    gm = v.mean(); cm = np.array([v[y == k].mean() for k in range(100)])
    sb = ((cm - gm) ** 2).mean(); sw = np.mean([v[y == k].var() for k in range(100)])
    return float(sb), float(sw), float(sb / (sb + sw))
for name, col in [("mean", 2), ("std", 3), ("p5", 4), ("p95", 5)]:
    res[f"between_within_{name}"] = between_within(R[:, col])  # (var of class means, mean within var, eta^2)
cm = np.array([R[y == k, 2].mean() for k in range(100)])
res["class_mean_pixel_range"] = [float(cm.min()), float(cm.max())]
np.savetxt(OUT / "per_image_stats.csv", R, delimiter=",", header="cls,inst,mean,std,p5,p95,min,max", fmt="%.5f")
np.save(OUT / "imgs32.npy", np.array(imgs32, dtype=np.float32)); np.save(OUT / "labels.npy", np.array(labels))
(OUT / "data_stats.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
