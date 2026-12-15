#!/usr/bin/env python3
"""CPU-only read of a COPY of latest_resume.pth (encoder-only + optimizer + scheduler). No GPU, no model import."""
import sys, json, torch
p = sys.argv[1]
ck = torch.load(p, map_location="cpu")
print("keys", list(ck.keys()), "epoch", ck["epoch"])
sd = ck["model"]; rows = []
nonfinite = 0
for k, v in sd.items():
    v = v.float(); nf = int((~torch.isfinite(v)).sum()); nonfinite += nf
    rows.append((k, tuple(v.shape), float(v.abs().mean()), float(v.abs().max()), float(v.std()) if v.numel() > 1 else 0.0, nf))
print("n tensors", len(sd), "total nonfinite", nonfinite)
def show(sub, n=40):
    r = [x for x in rows if sub in x[0]]
    for x in r[:n]: print(f"{x[0]:70s} {str(x[1]):22s} mean|w|={x[2]:.4g} max|w|={x[3]:.4g} std={x[4]:.4g}")
for s in ("patch_embed", "layers.0.blocks.0", "layers.3.blocks.1"): print("---", s); show(s, 14)
big = sorted(rows, key=lambda x: -x[3])[:10]
print("--- top max|w|"); [print(f"{x[0]:70s} max|w|={x[3]:.4g}") for x in big]
# optimizer state: exp_avg_sq scale (grad magnitude proxy)
opt = ck["optimizer"]; st = opt["state"]; vals = []
for i, s in st.items():
    if "exp_avg_sq" in s: vals.append(float(s["exp_avg_sq"].float().sqrt().mean()))
print("optimizer states", len(st), "mean sqrt(exp_avg_sq) per tensor: min %.3g median %.3g max %.3g" % (min(vals), sorted(vals)[len(vals)//2], max(vals)))
print("scheduler last_epoch", ck["scheduler"].get("last_epoch"), "lr", opt["param_groups"][0]["lr"])
json.dump({"epoch": ck["epoch"], "nonfinite": nonfinite}, open(sys.argv[2], "w"))

# ---- optional: relative weight change vs the seed-42 init (same construction order as the script: set_seed(42) -> model) ----
try:
    import random, numpy as np, importlib.util
    sys.path.insert(0, "/home/s2530007/BiUMamba/repos/ACDC_fractaldb60_25pct_exec")
    spec = importlib.util.spec_from_file_location("pf100", "/home/s2530007/BiUMamba/us_fractaldb100_a1a2_300ep_20261129/pretrain_fractaldb100.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    net = m.VMambaEncoderClassifier(); init = m_sd = net.encoder_state_dict()
    rel = []
    for k, v in sd.items():
        a, b = v.float(), init[k].float()
        rel.append((k, float((a - b).norm() / (b.norm() + 1e-12)), float(b.norm()), float(a.norm())))
    rr = sorted(rel, key=lambda x: -x[1])
    print("--- relative change ||w_t-w_0||/||w_0||: median %.3g, max %.3g, min %.3g" % (sorted(x[1] for x in rel)[len(rel)//2], rr[0][1], rr[-1][1]))
    for x in rr[:8]: print(f"top  {x[0]:70s} rel={x[1]:.3g} |w0|={x[2]:.3g} |wt|={x[3]:.3g}")
    for x in rr[-5:]: print(f"low  {x[0]:70s} rel={x[1]:.3g} |w0|={x[2]:.3g} |wt|={x[3]:.3g}")
except Exception as e:
    print("init comparison skipped:", repr(e)[:300])
