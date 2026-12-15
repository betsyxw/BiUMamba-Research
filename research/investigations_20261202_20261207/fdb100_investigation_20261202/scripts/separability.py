#!/usr/bin/env python3
"""CPU-only, read-only. (a) IFS params per class (b) rotation/shift-tolerant class separability tests (c) montages."""
import sys, os, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
os.nice(10)
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v, "3")
sys.path.insert(0, "/home/s2530007/BiUMamba/us_fractaldb_plan_20261128"); sys.dont_write_bytecode = True
import make_us_fractaldb as g
ROOT = Path("/home/s2530007/BiUMamba/us_fractaldb100_a1a2_300ep_20261129/data100/a1a2")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
res = {}
# (a) IFS params per class
Ps = [g.class_ifs(c, 42) for c in range(100)]
res["ifs_n_maps_hist"] = {int(k): int(v) for k, v in zip(*np.unique([len(P) for P in Ps], return_counts=True))}
flat = [P.reshape(-1) for P in Ps]
res["ifs_identical_pairs"] = int(sum(1 for i in range(100) for j in range(i+1, 100) if len(flat[i]) == len(flat[j]) and np.allclose(flat[i], flat[j])))
# distance between attractor point clouds is not needed; report max singular value stats
sv = np.array([np.linalg.svd(P[:, :4].reshape(-1, 2, 2), compute_uv=False)[:, 0].max() for P in Ps])
res["ifs_max_sv_range"] = [float(sv.min()), float(sv.max())]
# (b) separability
NS = 30
imgs, y = [], []
for ci in range(100):
    files = sorted((ROOT / f"c{ci:03d}").glob("*.png"))
    for j in np.linspace(0, len(files) - 1, NS).astype(int):
        imgs.append(np.asarray(Image.open(files[j]), dtype=np.float32) / 255.0); y.append(ci)
y = np.array(y); X64 = np.array([np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0 for a in imgs])
print("loaded", X64.shape, flush=True)
def feats(a):
    a = (a - a.min()) / (a.max() - a.min() + 1e-6)
    m = a > threshold_otsu(a)
    area = m.mean()
    ys, xs = np.nonzero(m)
    if len(ys) < 5: return np.zeros(40)
    cy, cx = ys.mean(), xs.mean(); r = np.hypot(ys - cy, xs - cx)
    prof = np.histogram(r, bins=12, range=(0, 40))[0] / len(ys)
    mu = lambda p, q: (((xs - cx) ** p) * ((ys - cy) ** q)).sum()
    m00 = len(ys); eta = lambda p, q: mu(p, q) / m00 ** (1 + (p + q) / 2)
    n20, n02, n11, n30, n12, n21, n03 = eta(2,0), eta(0,2), eta(1,1), eta(3,0), eta(1,2), eta(2,1), eta(0,3)
    h1 = n20 + n02; h2 = (n20 - n02) ** 2 + 4 * n11 ** 2; h3 = (n30 - 3*n12) ** 2 + (3*n21 - n03) ** 2; h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2
    lab, nc = ndi.label(m); per = (m ^ ndi.binary_erosion(m)).sum() / max(m.sum(), 1)
    hist = np.histogram(a, bins=12, range=(0, 1))[0] / a.size
    sp = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))); yy, xx = np.indices(a.shape); rr = np.hypot(yy - 32, xx - 32).astype(int)
    rad = np.bincount(rr.ravel(), sp.ravel())[:20] / np.maximum(np.bincount(rr.ravel())[:20], 1)
    rad = rad / (rad.sum() + 1e-9)
    return np.concatenate([[area, nc, per, h1, h2, h3, h4], prof, hist[:6], rad[:15]])[:40]
F = np.array([feats(a) for a in X64])
print("feats", F.shape, flush=True)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
skf = StratifiedKFold(5, shuffle=True, random_state=0)
def cv(clf, X):
    p = cross_val_predict(clf, X, y, cv=skf, n_jobs=3); return float((p == y).mean())
res["chance"] = 0.01
res["acc_invariant_feats_logreg"] = cv(make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0)), F)
res["acc_invariant_feats_rf"] = cv(RandomForestClassifier(200, n_jobs=3, random_state=0), F)
X32 = np.array([np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel() / 255.0 for a in X64])
res["acc_raw32_pixels_logreg"] = cv(make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, C=0.01)), X32)
print(res, flush=True)
# (b2) rotation-tolerant nearest neighbour on centred, scale-normalised soft mask (32x32)
def norm_img(a):
    a = (a - a.min()) / (a.max() - a.min() + 1e-6)
    m = (a > threshold_otsu(a)).astype(np.float32)
    ys, xs = np.nonzero(m)
    if len(ys) < 5: return np.zeros((32, 32), np.float32)
    cy, cx = ys.mean(), xs.mean(); s = np.sqrt(len(ys)) / 12.0     # scale by sqrt(area)
    # affine: output(32x32) coords -> input coords
    T = np.array([[s, 0], [0, s]]); off = np.array([cy, cx]) - T @ np.array([16, 16])
    return ndi.affine_transform(m, T, offset=off, order=1, output_shape=(32, 32), mode="constant").astype(np.float32)
sub = np.concatenate([np.where(y == c)[0][:20] for c in range(100)])
N = np.array([norm_img(X64[i]) for i in sub]); ys_ = y[sub]
angles = np.arange(0, 360, 10)
bank = np.array([ndi.rotate(n, ang, reshape=False, order=1) for n in N for ang in angles]).reshape(len(N), len(angles), -1)
def zn(v): v = v - v.mean(-1, keepdims=True); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
bank = zn(bank); Q = zn(N.reshape(len(N), -1))
best = np.full((len(N), len(N)), -1e9, np.float32)
for k in range(len(angles)):
    best = np.maximum(best, Q @ bank[:, k, :].T)
np.fill_diagonal(best, -1e9)
nn = best.argmax(1); res["acc_rotation_tolerant_1nn_mask32"] = float((ys_[nn] == ys_).mean()); res["rot1nn_n"] = int(len(N))
# also: same-class vs different-class mean best-correlation
same = (ys_[:, None] == ys_[None, :]); np.fill_diagonal(same, False)
dm = ~(ys_[:, None] == ys_[None, :])
res["rot_corr_same_class_mean"] = float(best[same].mean()); res["rot_corr_diff_class_mean"] = float(best[dm].mean())
(OUT / "separability.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
# (c) montages
def montage(arrs, ncol, path, size=128):
    rows = [np.hstack([np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((size, size))) for a in arrs[i:i+ncol]]) for i in range(0, len(arrs), ncol)]
    Image.fromarray(np.vstack(rows)).save(path)
montage([imgs[ci * NS + j] for ci in (0, 1, 2, 3, 61, 62, 99) for j in (0, 8, 16, 24, 29, 12)], 6, OUT / "montage_7classes_x6inst.png")
montage([imgs[5 * NS + j] for j in range(NS)][:24], 6, OUT / "montage_c005_24inst.png")
