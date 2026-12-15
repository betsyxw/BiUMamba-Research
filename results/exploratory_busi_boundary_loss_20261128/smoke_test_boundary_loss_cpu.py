#!/usr/bin/env python3
"""CPU smoke test for the Kervadec surface loss extension. Created 2026-11-28 (JST) for xuwen.
Run with cwd = busi_boundary_loss_20261128/repo. No GPU, no test split, writes only into ../records/."""
import contextlib, io, json, re, sys, time
from pathlib import Path
import numpy as np
import torch

BL = Path("/home/s2530007/BiUMamba/busi_boundary_loss_20261128")
assert Path.cwd().resolve() == BL / "repo"
sys.path.insert(0, str(BL / "repo"))
from experiments.BUSI_v1_clean_boundary.boundary_loss import (signed_distance_map, signed_distance_maps, kervadec_alpha,
                                                               SurfaceLoss, BceDiceSurfaceLoss)
res, ok = {}, True

def check(name, cond, info=None):
    global ok
    ok &= bool(cond); res[name] = {"pass": bool(cond), "info": info}; print(("PASS " if cond else "FAIL ") + name, info if info is not None else "")

# 1. toy SDM
m = np.zeros((32, 32), np.float32); m[10:20, 10:20] = 1
s = signed_distance_map(m)
check("sdm_inside_nonpositive", (s[m == 1] <= 0).all(), float(s[m == 1].min()))
check("sdm_outside_positive", (s[m == 0] > 0).all(), float(s[m == 0].min()))
check("sdm_inner_boundary_zero", s[10, 15] == 0 and s[19, 15] == 0)
check("sdm_center_value", abs(s[14, 14] + 4.0) < 1e-6, float(s[14, 14]))
check("sdm_empty_mask_zero", (signed_distance_map(np.zeros((32, 32))) == 0).all())
# 2. surface loss ordering & empty-mask skipping
gt = torch.from_numpy(m)[None, None]; sdm = signed_distance_maps(gt)
sl = SurfaceLoss()
perfect = sl(gt.clone(), sdm); shifted = sl(torch.roll(gt, 5, dims=3), sdm); zero = sl(torch.zeros_like(gt), sdm)
check("surface_perfect_lt_zero_lt_shifted_or_ordered", float(perfect) < float(zero) and float(perfect) < float(shifted),
      {"perfect": float(perfect), "zero": float(zero), "shifted": float(shifted)})
empty = torch.zeros_like(gt); both_gt = torch.cat([gt, empty]); both_sdm = signed_distance_maps(both_gt)
p = torch.rand(2, 1, 32, 32)
with_empty = sl(p, both_sdm); only_pos = sl(p[:1], both_sdm[:1])
check("empty_gt_sample_skipped", abs(float(with_empty) - float(only_pos)) < 1e-7, {"with_empty": float(with_empty), "only_pos": float(only_pos)})
all_empty = sl(p, torch.zeros(2, 1, 32, 32))
check("all_empty_batch_zero", float(all_empty) == 0.0)
pp = torch.rand(2, 1, 32, 32, requires_grad=True)
loss = BceDiceSurfaceLoss()(pp, both_gt, both_sdm, 0.5); loss.backward()
check("combined_loss_grad_finite", torch.isfinite(pp.grad).all() and torch.isfinite(loss), float(loss))
check("alpha_schedule", [kervadec_alpha(e) for e in (1, 2, 50, 99, 100, 300)] == [0.01, 0.02, 0.5, 0.99, 0.99, 0.99],
      [kervadec_alpha(e) for e in (1, 2, 50, 99, 100, 300)])
# 3. real train data after frozen augmentation (2 items)
from experiments.BUSI_v1_clean.dataset_busi_v1_clean import BUSIV1CleanDataset
prot = BL / "repo/research/protocols/busi_v1_clean"
ds = BUSIV1CleanDataset(Path("/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT"), prot, "train")
check("train_items", len(ds) == 371, len(ds))
import random; random.seed(0); torch.manual_seed(0)
idx_pos = next(i for i, r in enumerate(ds.rows) if r["class_name"] != "normal"); idx_norm = next(i for i, r in enumerate(ds.rows) if r["class_name"] == "normal")
items = [ds[idx_pos], ds[idx_norm]]
mk = torch.stack([it["mask"] for it in items]); sd = signed_distance_maps(mk)
check("real_sdm_sign_consistent", bool((sd[0][mk[0] > 0.5] <= 0).all() and (sd[0][mk[0] < 0.5] > 0).all()))
check("real_normal_sdm_zero", bool((sd[1] == 0).all()) and float(mk[1].sum()) == 0.0)
# 4. CPU forward/backward with reference scan, 2 iterations of batch 2 (pos + normal)
import models.vmunet.vmamba as vm
from models.vmunet.vmunet import VMUNet
from experiments.BUSI_v1_clean_boundary.config_busi_v1_clean_bl import BUSIV1CleanBLConfig as config
from utils import get_optimizer
vm.selective_scan_fn = vm.selective_scan_ref
cfg = dict(config.model_config)
torch.manual_seed(42)
model = VMUNet(num_classes=1, input_channels=3, depths=cfg["depths"], depths_decoder=cfg["depths_decoder"],
               drop_path_rate=cfg["drop_path_rate"], load_ckpt_path=cfg["load_ckpt_path"], scan_fusion="grouped_2d_bidirectional_sum")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    model.load_from()
upd = [int(x) for x in re.findall(r"update: (\d+)", buf.getvalue())]
check("pretrained_load_counts", upd == [117, 91], upd)
opt = get_optimizer(config, model); model.train()
x = torch.stack([it["image"] for it in items]).float()
losses = []
for it in range(2):
    t0 = time.perf_counter(); opt.zero_grad()
    pr = model(x); l = config.criterion(pr, mk.float(), sd, kervadec_alpha(it + 1)); l.backward()
    gn = float(sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5)
    opt.step(); losses.append({"loss": float(l), "terms": dict(config.criterion.last_terms), "grad_norm": gn, "seconds": time.perf_counter() - t0})
    print("iter", it, losses[-1], flush=True)
check("cpu_fwd_bwd_finite", all(np.isfinite(d["loss"]) and np.isfinite(d["grad_norm"]) and d["grad_norm"] > 0 for d in losses), losses)
res["overall_pass"] = bool(ok)
out = BL / "records/SMOKE_TEST_RESULT.json"; assert not out.exists()
out.write_text(json.dumps(res, indent=2, default=str) + "\n")
print("OVERALL", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
