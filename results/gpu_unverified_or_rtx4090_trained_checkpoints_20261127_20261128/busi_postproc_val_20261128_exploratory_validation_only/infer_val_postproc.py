#!/usr/bin/env python3
"""BUSI v1_clean VALIDATION-ONLY re-inference (CPU reference scan) + post-processing diagnosis.
Created 2026-11-28 (JST) for xuwen. Run with cwd = busi_postproc_val_20261128/repo.
No test data is constructed: BUSIV1CleanDataset only allows train/validation.
Stage 1: sanity check vs recorded validation metrics (pre-declared tolerance). Stop if any run fails.
Stage 2: post-processing variants on saved validation predictions (pre-declared grid)."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

N = Path("/home/s2530007/BiUMamba/busi_postproc_val_20261128")
REPO = N / "repo"
assert Path.cwd().resolve() == REPO, Path.cwd()
sys.path.insert(0, str(REPO))
import models.vmunet.vmamba as vm  # noqa: E402
from models.vmunet.vmunet import VMUNet  # noqa: E402
from experiments.BUSI_v1_clean.config_busi_v1_clean import BUSIV1CleanConfig as config  # noqa: E402
from experiments.BUSI_v1_clean.dataset_busi_v1_clean import BUSIV1CleanDataset  # noqa: E402
from experiments.BUSI_v1_clean.validation_busi_v1_clean import _positive_metrics  # noqa: E402  (frozen evaluator logic)

RUNS = [("E1", 42), ("E1", 3407), ("E1", 2026), ("E2_modify_2", 42), ("E2_modify_2", 3407), ("E2_modify_2", 2026)]
SCAN = {"E1": "original", "E2_modify_2": "grouped_2d_bidirectional_sum"}
# Pre-declared (before any result was seen):
TOL_DICE, TOL_HD95 = 1e-3, 0.5          # CPU reference scan vs CUDA kernel tolerance on mean val metrics
RM_GRID = [10, 25, 50, 100, 200, 400]   # remove 8-connected components smaller than N px (224x224 padded frame)
STRUCT8 = np.ones((3, 3), dtype=bool)
AC_CONFIGS = [("chanvese", 5, None), ("chanvese", 20, None),
              ("gac", 5, -1), ("gac", 5, 0), ("gac", 5, 1), ("gac", 20, -1), ("gac", 20, 0), ("gac", 20, 1)]


def run_dir(method, seed):
    return N / "checkpoints" / (("e1" if method == "E1" else "e2_modify_2") + f"_seed{seed}")


def aggregate(preds, gts, classes):
    """Same aggregation as validation_busi_v1_clean.evaluate_validation."""
    pos = defaultdict(lambda: defaultdict(list)); nec, nfp = [], []
    for p, g, c in zip(preds, gts, classes):
        if g.any():
            d, h, s = _positive_metrics(p, g)
            pos[c]["dice"].append(d); pos[c]["hd95"].append(h); pos[c]["nsd"].append(s)
        else:
            nec.append(float(not p.any())); nfp.append(float(p.mean()))
    ad = pos["benign"]["dice"] + pos["malignant"]["dice"]
    ah = pos["benign"]["hd95"] + pos["malignant"]["hd95"]
    an = pos["benign"]["nsd"] + pos["malignant"]["nsd"]
    return {"lesion_positive_mean_dice": float(np.mean(ad)), "lesion_positive_mean_hd95_px": float(np.mean(ah)),
            "lesion_positive_mean_nsd_at_2px": float(np.mean(an)), "lesion_positive_count": len(ad),
            "normal_empty_mask_accuracy": float(np.mean(nec)) if nec else float("nan"),
            "normal_mean_false_positive_area_fraction": float(np.mean(nfp)) if nfp else float("nan"),
            "normal_count": len(nec),
            "benign_dice": float(np.mean(pos["benign"]["dice"])), "malignant_dice": float(np.mean(pos["malignant"]["dice"])),
            "benign_hd95_px": float(np.mean(pos["benign"]["hd95"])), "malignant_hd95_px": float(np.mean(pos["malignant"]["hd95"]))}


def infer(method, seed, ds, batch, limit):
    rd = run_dir(method, seed)
    ck = torch.load(rd / "best_validation.pth", map_location="cpu")
    cfg = dict(config.model_config)
    model = VMUNet(num_classes=cfg["num_classes"], input_channels=cfg["input_channels"], depths=cfg["depths"],
                   depths_decoder=cfg["depths_decoder"], drop_path_rate=cfg["drop_path_rate"], load_ckpt_path=None,
                   scan_fusion=SCAN[method])
    missing = model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    n = len(ds) if limit is None else min(limit, len(ds))
    probs, gts, classes, gids, grays = [], [], [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, n, batch):
            items = [ds[i] for i in range(s, min(n, s + batch))]
            x = torch.stack([it["image"] for it in items]).float()
            y = model(x)[:, 0].numpy()
            for it, pr in zip(items, y):
                probs.append(pr.astype(np.float32)); gts.append(it["mask"][0].numpy() >= 0.5)
                classes.append(it["class_name"]); gids.append(it["group_id"]); grays.append(it["image"].numpy().mean(0))
            print(f"{method} seed{seed} {len(probs)}/{n} {time.perf_counter()-t0:.1f}s", flush=True)
    info = {"checkpoint_epoch": int(ck["epoch"]), "recorded_validation_metrics": ck["validation_metrics"],
            "selection_rule": ck.get("selection_rule"), "inference_seconds_cpu": time.perf_counter() - t0,
            "load_state_dict": str(missing)}
    return np.stack(probs), np.stack(gts), classes, gids, np.stack(grays), info


def postproc_variants(p):
    out = {"raw": p, "fill_holes": ndi.binary_fill_holes(p)}
    lab, n = ndi.label(p, structure=STRUCT8)
    if n:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        lcc = lab == int(np.argmax(sizes))
    else:
        sizes = np.zeros(1, int); lcc = p.copy()
    out["largest_cc"] = lcc; out["largest_cc+fill"] = ndi.binary_fill_holes(lcc)
    for t in RM_GRID:
        keep = np.isin(lab, [i for i in range(1, n + 1) if sizes[i] >= t]) if n else p.copy()
        out[f"rm_lt{t}"] = keep; out[f"rm_lt{t}+fill"] = ndi.binary_fill_holes(keep)
    return out


def active_contours(p, gray):
    from skimage.segmentation import morphological_chan_vese, morphological_geodesic_active_contour, inverse_gaussian_gradient
    out = {}
    g = inverse_gaussian_gradient(gray.astype(float), alpha=100, sigma=2)
    for kind, it, bal in AC_CONFIGS:
        name = f"ac_{kind}_it{it}" + ("" if bal is None else f"_b{bal}")
        if not p.any():
            out[name] = p.copy(); continue
        if kind == "chanvese":
            r = morphological_chan_vese(gray.astype(float), it, init_level_set=p.astype(np.int8), smoothing=1)
        else:
            r = morphological_geodesic_active_contour(g, it, init_level_set=p.astype(np.int8), smoothing=1, balloon=bal)
        out[name] = r.astype(bool)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="dry run: first K val items, one run only")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vm.selective_scan_fn = vm.selective_scan_ref  # CPU reference scan (as in busi_g4_single_20261127/cpu_preflight.py)
    a.out.mkdir(parents=True, exist_ok=False)
    data = Path("/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT")
    prot = REPO / "research/protocols/busi_v1_clean"
    ds = BUSIV1CleanDataset(data, prot, "validation")
    assert len(ds) == 53
    runs = RUNS[:1] if a.limit else RUNS
    sanity, cache = [], {}
    for method, seed in runs:
        probs, gts, classes, gids, grays, info = infer(method, seed, ds, a.batch, a.limit)
        preds = probs >= 0.5
        rd = a.out / "val_predictions" / f"{method}_seed{seed}"
        (rd / "png").mkdir(parents=True)
        np.savez_compressed(rd / "val_probabilities.npz", probs=probs.astype(np.float32), group_ids=np.array(gids))
        for gid, pr in zip(gids, preds):
            Image.fromarray(pr.astype(np.uint8) * 255).save(rd / "png" / f"{gid}.png")
        m = aggregate(preds, gts, classes) if a.limit is None else {}
        rec = info["recorded_validation_metrics"]
        summ = json.loads((run_dir(method, seed) / "training_summary.json").read_text())
        row = {"method": method, "seed": seed, "checkpoint_epoch": info["checkpoint_epoch"],
               "summary_best_epoch": summ.get("best_validation_epoch"),
               "recorded_dice": rec["lesion_positive_mean_dice"], "recorded_hd95_px": rec["lesion_positive_mean_hd95_px"],
               "summary_dice": summ.get("best_validation_lesion_positive_dice"),
               "cpu_reinfer_dice": m.get("lesion_positive_mean_dice"), "cpu_reinfer_hd95_px": m.get("lesion_positive_mean_hd95_px"),
               "inference_seconds_cpu": info["inference_seconds_cpu"], "load_state_dict": info["load_state_dict"]}
        if a.limit is None:
            row["abs_diff_dice"] = abs(row["cpu_reinfer_dice"] - row["recorded_dice"])
            row["abs_diff_hd95_px"] = abs(row["cpu_reinfer_hd95_px"] - row["recorded_hd95_px"])
            row["pass"] = bool(row["abs_diff_dice"] <= TOL_DICE and row["abs_diff_hd95_px"] <= TOL_HD95
                               and row["checkpoint_epoch"] == row["summary_best_epoch"])
        sanity.append(row); print("SANITY", json.dumps(row), flush=True)
        cache[(method, seed)] = (preds, gts, classes, gids, grays)
    (a.out / "sanity_check.json").write_text(json.dumps({"tolerance": {"dice": TOL_DICE, "hd95_px": TOL_HD95}, "runs": sanity}, indent=2) + "\n")
    if a.limit:
        print("DRYRUN_DONE"); return
    if not all(r["pass"] for r in sanity):
        (a.out / "SANITY_FAIL.txt").write_text("Sanity check failed; post-processing NOT run.\n")
        print("SANITY_FAIL"); sys.exit(3)
    rows = []
    for (method, seed), (preds, gts, classes, gids, grays) in cache.items():
        variants = defaultdict(list)
        t0 = time.perf_counter()
        ac_ok = True
        for p, gray in zip(preds, grays):
            v = postproc_variants(p)
            if ac_ok:
                try:
                    v.update(active_contours(p, gray))
                except Exception as e:  # recorded, not fixed; AC variants dropped
                    (a.out / "ACTIVE_CONTOUR_ERROR.txt").write_text(repr(e) + "\n"); ac_ok = False
            for k, mask in v.items():
                variants[k].append(mask)
        for k, masks in variants.items():
            if len(masks) != len(preds):
                continue
            rows.append({"method": method, "seed": seed, "variant": k, **aggregate(masks, gts, classes)})
        print(f"postproc {method} seed{seed} done {time.perf_counter()-t0:.1f}s", flush=True)
    with (a.out / "val_postproc_per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = []
    for method in ("E1", "E2_modify_2"):
        raw = {r["seed"]: r for r in rows if r["method"] == method and r["variant"] == "raw"}
        for var in sorted({r["variant"] for r in rows}):
            rs = sorted([r for r in rows if r["method"] == method and r["variant"] == var], key=lambda r: r["seed"])
            if len(rs) != 3:
                continue
            d = np.array([r["lesion_positive_mean_dice"] for r in rs]); hh = np.array([r["lesion_positive_mean_hd95_px"] for r in rs])
            dd = d - np.array([raw[r["seed"]]["lesion_positive_mean_dice"] for r in rs])
            dh = hh - np.array([raw[r["seed"]]["lesion_positive_mean_hd95_px"] for r in rs])
            summ.append({"method": method, "variant": var, "n_seeds": 3,
                         "dice_mean": d.mean(), "dice_std_ddof1": d.std(ddof=1), "hd95_px_mean": hh.mean(), "hd95_px_std_ddof1": hh.std(ddof=1),
                         "delta_dice_vs_raw_mean": dd.mean(), "delta_dice_vs_raw_std_ddof1": dd.std(ddof=1),
                         "delta_hd95_vs_raw_mean": dh.mean(), "delta_hd95_vs_raw_std_ddof1": dh.std(ddof=1),
                         "normal_empty_acc_mean": float(np.mean([r["normal_empty_mask_accuracy"] for r in rs]))})
    with (a.out / "val_postproc_summary_mean_std.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    sel = {}
    for method in ("E1", "E2_modify_2"):
        cand = [s for s in summ if s["method"] == method and s["variant"] in [f"rm_lt{t}" for t in RM_GRID]]
        cand.sort(key=lambda s: (-round(s["dice_mean"], 12), round(s["hd95_px_mean"], 12), int(s["variant"][5:])))
        sel[method] = {"selected_variant": cand[0]["variant"], "dice_mean": cand[0]["dice_mean"], "hd95_px_mean": cand[0]["hd95_px_mean"]}
    (a.out / "val_selection_N.json").write_text(json.dumps({"rule": "max 3-seed mean val Dice, then min mean HD95, then smaller N",
                                                            "grid": RM_GRID, "selection": sel}, indent=2) + "\n")
    print("ALL_DONE", json.dumps(sel), flush=True)


if __name__ == "__main__":
    main()
