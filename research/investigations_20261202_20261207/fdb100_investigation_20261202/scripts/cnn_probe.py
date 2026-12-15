#!/usr/bin/env python3
"""CPU-only tiny-CNN learnability probe on data100/a1a2 (read-only). 100 classes, NTR train + NVA val per class, 64x64 gray.
Uses held-out instances (val = different instance ids). Adam lr 1e-3, no warmup. Writes only to OUT. NO GPU."""
import sys, os, time, json
from pathlib import Path
import numpy as np
from PIL import Image
os.nice(10)
import torch, torch.nn as nn
torch.set_num_threads(3); torch.manual_seed(0); np.random.seed(0)
ROOT = Path("/home/s2530007/BiUMamba/us_fractaldb100_a1a2_300ep_20261129/data100/a1a2")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
NTR, NVA, EP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
def load(ci, lo, hi):
    return [np.asarray(Image.open(ROOT / f"c{ci:03d}" / f"c{ci:03d}_{j:04d}.png").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0 for j in range(lo, hi)]
t0 = time.time()
Xtr = np.array([a for c in range(100) for a in load(c, 0, NTR)]); ytr = np.repeat(np.arange(100), NTR)
Xva = np.array([a for c in range(100) for a in load(c, 900, 900 + NVA)]); yva = np.repeat(np.arange(100), NVA)
print("loaded", Xtr.shape, Xva.shape, round(time.time() - t0, 1), "s", flush=True)
Xtr, Xva = torch.tensor(Xtr)[:, None], torch.tensor(Xva)[:, None]; ytr, yva = torch.tensor(ytr), torch.tensor(yva)
def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
net = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), blk(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 100))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); crit = nn.CrossEntropyLoss()
hist = []
for ep in range(1, EP + 1):
    net.train(); perm = torch.randperm(len(Xtr)); tl = tc = 0
    for i in range(0, len(perm), 64):
        idx = perm[i:i + 64]; x = Xtr[idx]
        if np.random.rand() < 0.5: x = x.flip(3)
        opt.zero_grad(); out = net(x); loss = crit(out, ytr[idx]); loss.backward(); opt.step()
        tl += loss.item() * len(idx); tc += (out.argmax(1) == ytr[idx]).sum().item()
    net.eval()
    with torch.no_grad():
        o = net(Xva); vl = crit(o, yva).item(); va = (o.argmax(1) == yva).float().mean().item()
    hist.append(dict(epoch=ep, train_loss=tl / len(Xtr), train_acc=tc / len(Xtr), val_loss=vl, val_acc=va, t=round(time.time() - t0, 1)))
    print(json.dumps(hist[-1]), flush=True)
(OUT / "cnn_probe.json").write_text(json.dumps(hist, indent=2))
