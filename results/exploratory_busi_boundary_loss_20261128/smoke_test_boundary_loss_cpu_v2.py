#!/usr/bin/env python3
"""CPU smoke test v2 for the Kervadec surface-loss extension. Created 2026-11-28 (JST) for xuwen.
NEW FILE. Does not replace smoke_test_boundary_loss_cpu.py (that file is left untouched).
Run with cwd = busi_boundary_loss_20261128/repo. No GPU, no test split.
Writes only into ../records/ under SMOKE_V2_* names.

Step 1: unit tests on toy masks (including empty mask) and one real train pair after frozen augmentation.
Step 2: one CPU forward+backward, batch size 1, one iteration, with the selective-scan reference path.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

BL = Path("/home/s2530007/BiUMamba/busi_boundary_loss_20261128")
assert Path.cwd().resolve() == BL / "repo", Path.cwd()
sys.path.insert(0, str(BL / "repo"))

from experiments.BUSI_v1_clean_boundary.boundary_loss import (  # noqa: E402
    BceDiceSurfaceLoss,
    SurfaceLoss,
    kervadec_alpha,
    signed_distance_map,
    signed_distance_maps,
)

RESULT_PATH = BL / "records/SMOKE_V2_RESULT.json"


def _check(store, name, cond, info=None):
    store[name] = {"pass": bool(cond), "info": info}
    print(("PASS " if cond else "FAIL ") + name, "" if info is None else info, flush=True)
    return bool(cond)


def run_unit_tests():
    print("=== STEP 1: unit tests ===", flush=True)
    results = {}
    ok = True

    m = np.zeros((32, 32), np.float32)
    m[10:20, 10:20] = 1
    s = signed_distance_map(m)
    ok &= _check(results, "sdm_inside_nonpositive", bool((s[m == 1] <= 0).all()), float(s[m == 1].min()))
    ok &= _check(results, "sdm_outside_positive", bool((s[m == 0] > 0).all()), float(s[m == 0].min()))
    ok &= _check(results, "sdm_inner_boundary_zero", bool(s[10, 15] == 0 and s[19, 15] == 0))
    ok &= _check(results, "sdm_center_value", abs(float(s[14, 14]) + 4.0) < 1e-6, float(s[14, 14]))
    ok &= _check(results, "sdm_empty_mask_zero", bool((signed_distance_map(np.zeros((32, 32))) == 0).all()))

    gt = torch.from_numpy(m)[None, None]
    sdm = signed_distance_maps(gt)
    sl = SurfaceLoss()
    perfect = sl(gt.clone(), sdm)
    shifted = sl(torch.roll(gt, 5, dims=3), sdm)
    zero = sl(torch.zeros_like(gt), sdm)
    ok &= _check(
        results,
        "surface_perfect_lt_zero_and_shifted",
        float(perfect) < float(zero) and float(perfect) < float(shifted),
        {"perfect": float(perfect), "zero": float(zero), "shifted": float(shifted)},
    )

    empty = torch.zeros_like(gt)
    both_gt = torch.cat([gt, empty])
    both_sdm = signed_distance_maps(both_gt)
    p = torch.rand(2, 1, 32, 32)
    with_empty = sl(p, both_sdm)
    only_pos = sl(p[:1], both_sdm[:1])
    ok &= _check(
        results,
        "empty_gt_sample_skipped",
        abs(float(with_empty) - float(only_pos)) < 1e-7,
        {"with_empty": float(with_empty), "only_pos": float(only_pos)},
    )
    all_empty = sl(p, torch.zeros(2, 1, 32, 32))
    ok &= _check(results, "all_empty_batch_zero", float(all_empty) == 0.0, float(all_empty))

    pp = torch.rand(2, 1, 32, 32, requires_grad=True)
    loss = BceDiceSurfaceLoss()(pp, both_gt, both_sdm, 0.5)
    loss.backward()
    ok &= _check(
        results,
        "combined_loss_grad_finite",
        bool(torch.isfinite(pp.grad).all() and torch.isfinite(loss)),
        {"loss": float(loss), "grad_norm": float(pp.grad.norm())},
    )

    schedule = [kervadec_alpha(e) for e in (1, 2, 50, 99, 100, 300)]
    ok &= _check(results, "alpha_schedule", schedule == [0.01, 0.02, 0.5, 0.99, 0.99, 0.99], schedule)

    from experiments.BUSI_v1_clean.dataset_busi_v1_clean import BUSIV1CleanDataset

    prot = BL / "repo/research/protocols/busi_v1_clean"
    ds = BUSIV1CleanDataset(Path("/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT"), prot, "train")
    ok &= _check(results, "train_items", len(ds) == 371, len(ds))
    import random

    random.seed(0)
    torch.manual_seed(0)
    idx_pos = next(i for i, r in enumerate(ds.rows) if r["class_name"] != "normal")
    idx_norm = next(i for i, r in enumerate(ds.rows) if r["class_name"] == "normal")
    item_pos, item_norm = ds[idx_pos], ds[idx_norm]
    mk = torch.stack([item_pos["mask"], item_norm["mask"]])
    sd = signed_distance_maps(mk)
    ok &= _check(
        results,
        "real_sdm_sign_consistent",
        bool((sd[0][mk[0] > 0.5] <= 0).all() and (sd[0][mk[0] < 0.5] > 0).all()),
        {"pos_index": idx_pos, "class": item_pos["class_name"]},
    )
    ok &= _check(
        results,
        "real_normal_sdm_zero",
        bool((sd[1] == 0).all()) and float(mk[1].sum()) == 0.0,
        {"norm_index": idx_norm},
    )
    results["overall_pass"] = bool(ok)
    results["pos_index"] = int(idx_pos)
    results["norm_index"] = int(idx_norm)
    print("UNIT_TESTS", "PASS" if ok else "FAIL", flush=True)
    return ok, results, item_pos


def run_forward_backward(item_pos):
    print("=== STEP 2: CPU forward+backward, batch 1, 1 iteration ===", flush=True)
    import models.vmunet.vmamba as vm
    from experiments.BUSI_v1_clean_boundary.config_busi_v1_clean_bl import BUSIV1CleanBLConfig as config
    from models.vmunet.vmunet import VMUNet
    from utils import get_optimizer

    vm.selective_scan_fn = vm.selective_scan_ref
    cfg = dict(config.model_config)
    torch.manual_seed(42)
    model = VMUNet(
        num_classes=1,
        input_channels=3,
        depths=cfg["depths"],
        depths_decoder=cfg["depths_decoder"],
        drop_path_rate=cfg["drop_path_rate"],
        load_ckpt_path=cfg["load_ckpt_path"],
        scan_fusion="grouped_2d_bidirectional_sum",
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.load_from()
    upd = [int(x) for x in re.findall(r"update: (\d+)", buf.getvalue())]
    load_ok = upd == [117, 91]
    print("pretrained_load_counts", upd, "PASS" if load_ok else "FAIL", flush=True)

    opt = get_optimizer(config, model)
    model.train()
    x = item_pos["image"].unsqueeze(0).float()
    mk = item_pos["mask"].unsqueeze(0).float()
    sd = signed_distance_maps(mk)
    alpha = kervadec_alpha(1)

    t0 = time.perf_counter()
    opt.zero_grad()
    pr = model(x)
    loss = config.criterion(pr, mk, sd, alpha)
    loss.backward()
    grad_norm = float(sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5)
    grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    loss_finite = bool(torch.isfinite(loss))
    opt.step()
    seconds = time.perf_counter() - t0
    terms = dict(config.criterion.last_terms)
    record = {
        "pretrained_load_counts": upd,
        "pretrained_load_ok": load_ok,
        "batch_size": 1,
        "iterations": 1,
        "scan_fusion": "grouped_2d_bidirectional_sum",
        "alpha": alpha,
        "loss": float(loss),
        "loss_finite": loss_finite,
        "terms": terms,
        "grad_norm": grad_norm,
        "gradients_finite": bool(grads_finite),
        "output_shape": list(pr.shape),
        "output_finite": bool(torch.isfinite(pr).all()),
        "seconds": seconds,
    }
    ok = bool(load_ok and loss_finite and grads_finite and np.isfinite(grad_norm) and grad_norm > 0)
    record["pass"] = ok
    print("FWD_BWD", json.dumps(record), flush=True)
    print("FWD_BWD", "PASS" if ok else "FAIL", flush=True)
    return ok, record


def main():
    if RESULT_PATH.exists():
        print("Refusing to overwrite", RESULT_PATH, flush=True)
        sys.exit(2)
    unit_ok, unit_results, item_pos = run_unit_tests()
    fwd_ok, fwd_results = run_forward_backward(item_pos)
    overall = bool(unit_ok and fwd_ok)
    payload = {
        "unit_tests": unit_results,
        "forward_backward": fwd_results,
        "overall_pass": overall,
        "finished_jst": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print("OVERALL", "PASS" if overall else "FAIL", flush=True)
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
