#!/usr/bin/env python3
"""Figure 6.8 support: BUSI v1_clean VALIDATION-ONLY CPU re-inference of 4 Hakusan-A100 E2_modify_2 checkpoints
(ImageNet busi_e2_a100_matched seeds 42/3407; FractalDB-1k busi_fractaldb1k seeds 42/3407).
Adapted copy of busi_postproc_val_20261128/infer_val_postproc.py (created 2026-12-13 JST for xuwen, approved by Betsy).
BUSIV1CleanDataset only accepts train/validation and only reads splits/validation_groups.txt here: no test data is touched.
Outputs: sanity_check.json (pre-declared tolerance Dice 1e-3, HD95 0.5 px), per_case_val.csv, cases/<run>/<group>.npz."""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

N = Path("/home/s2530007/BiUMamba/busi_fig6_8_val_qualitative_20261213")
REPO = N / "repo"
assert Path.cwd().resolve() == REPO, Path.cwd()
sys.path.insert(0, str(REPO))
import models.vmunet.vmamba as vm  # noqa: E402
from models.vmunet.vmunet import VMUNet  # noqa: E402
from experiments.BUSI_v1_clean.config_busi_v1_clean import BUSIV1CleanConfig as config  # noqa: E402
from experiments.BUSI_v1_clean.dataset_busi_v1_clean import BUSIV1CleanDataset  # noqa: E402
from experiments.BUSI_v1_clean.validation_busi_v1_clean import _positive_metrics  # noqa: E402

R = Path("/home/s2530007/BiUMamba")
RUNS = {
    "imagenet_seed42": R / "busi_e2_a100_matched_20261129/runs/e2_modify_2_busi_v1_clean_full300_seed42_job1145350/training",
    "imagenet_seed3407": R / "busi_e2_a100_matched_20261129/runs/e2_modify_2_busi_v1_clean_full300_seed3407_job1145351/training",
    "fdb1k_seed42": R / "finetune_fdb1k_prep_20261207/runs/busi_fractaldb1k_B_sub300_seed42_job1228682/training",
    "fdb1k_seed3407": R / "finetune_fdb1k_prep_20261207/runs/busi_fractaldb1k_B_sub300_seed3407_job1228687/training",
}
TOL_DICE, TOL_HD95 = 1e-3, 0.5


def infer(run, ds, batch):
    td = RUNS[run]
    ck = torch.load(td / "checkpoints" / "best_validation.pth", map_location="cpu")
    cfg = dict(config.model_config)
    model = VMUNet(num_classes=cfg["num_classes"], input_channels=cfg["input_channels"], depths=cfg["depths"],
                   depths_decoder=cfg["depths_decoder"], drop_path_rate=cfg["drop_path_rate"], load_ckpt_path=None,
                   scan_fusion="grouped_2d_bidirectional_sum")
    msg = model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(ds), batch):
            items = [ds[i] for i in range(s, min(len(ds), s + batch))]
            x = torch.stack([it["image"] for it in items]).float()
            y = model(x)[:, 0].numpy()
            for it, pr in zip(items, y):
                out.append(dict(gid=it["group_id"], sid=it["sample_id"], cls=it["class_name"], prob=pr.astype(np.float32),
                                gt=it["mask"][0].numpy() >= 0.5, img=it["image"].numpy().mean(0).astype(np.float32)))
            print(f"{run} {len(out)}/{len(ds)} {time.perf_counter()-t0:.1f}s", flush=True)
    return out, dict(checkpoint_epoch=int(ck["epoch"]), load_state_dict=str(msg), inference_seconds_cpu=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vm.selective_scan_fn = vm.selective_scan_ref  # CPU reference scan (same as busi_postproc_val_20261128)
    a.out.mkdir(parents=True, exist_ok=False)
    ds = BUSIV1CleanDataset(R / "datasets/Dataset_BUSI_with_GT", REPO / "research/protocols/busi_v1_clean", "validation")
    assert len(ds) == 53
    per_case = defaultdict(dict)
    sanity = []
    for run in RUNS:
        items, info = infer(run, ds, a.batch)
        cd = a.out / "cases" / run
        cd.mkdir(parents=True)
        pos_d, pos_h = [], []
        for it in items:
            pred = it["prob"] >= 0.5
            np.savez_compressed(cd / f"{it['gid']}.npz", image=it["img"], gt=it["gt"], pred=pred, prob=it["prob"])
            pc = per_case[it["gid"]]
            pc.update(group_id=it["gid"], sample_id=it["sid"], class_name=it["cls"], gt_area_px=int(it["gt"].sum()))
            if it["gt"].any():
                d, h, n = _positive_metrics(pred, it["gt"])
                pos_d.append(d); pos_h.append(h)
                pc.update({f"{run}_dice": d, f"{run}_hd95_px": h, f"{run}_nsd2px": n})
            else:
                pc.update({f"{run}_dice": "", f"{run}_hd95_px": "", f"{run}_nsd2px": "", f"{run}_normal_fp_fraction": float(pred.mean())})
        summ = json.loads((RUNS[run] / "training_summary.json").read_text())
        row = dict(run=run, checkpoint_epoch=info["checkpoint_epoch"], summary_best_epoch=summ["best_validation_epoch"],
                   recorded_dice=summ["best_validation_lesion_positive_dice"], recorded_hd95_px=summ["best_validation_lesion_positive_hd95_px"],
                   cpu_reinfer_dice=float(np.mean(pos_d)), cpu_reinfer_hd95_px=float(np.mean(pos_h)), n_lesion_positive=len(pos_d),
                   inference_seconds_cpu=info["inference_seconds_cpu"], load_state_dict=info["load_state_dict"])
        row["abs_diff_dice"] = abs(row["cpu_reinfer_dice"] - row["recorded_dice"])
        row["abs_diff_hd95_px"] = abs(row["cpu_reinfer_hd95_px"] - row["recorded_hd95_px"])
        row["pass"] = bool(row["abs_diff_dice"] <= TOL_DICE and row["abs_diff_hd95_px"] <= TOL_HD95
                           and row["checkpoint_epoch"] == row["summary_best_epoch"] and len(pos_d) == 46)
        sanity.append(row); print("SANITY", json.dumps(row), flush=True)
    (a.out / "sanity_check.json").write_text(json.dumps({"tolerance": {"dice": TOL_DICE, "hd95_px": TOL_HD95}, "runs": sanity}, indent=2) + "\n")
    rows = [per_case[g] for g in sorted(per_case)]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("group_id", "sample_id", "class_name", "gt_area_px"), k))
    with (a.out / "per_case_val.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if not all(r["pass"] for r in sanity):
        (a.out / "SANITY_FAIL.txt").write_text("Sanity check failed.\n"); print("SANITY_FAIL"); sys.exit(3)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
