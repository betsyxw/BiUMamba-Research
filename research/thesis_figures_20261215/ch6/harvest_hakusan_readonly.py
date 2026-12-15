#!/usr/bin/env python3
"""READ-ONLY harvest of Chapter-6 downstream results on Hakusan (A100 only).
Run via:  ssh ... s2530007@hakusan1 'python3 -' < harvest_hakusan_readonly.py > data/ch6_results.json
Only reads training_summary.json / validation_history.json / EXIT_CODE.txt / isolated_test/manifest.json
(ACDC isolated test only; BUSI test is never read; BUSI summaries have test_dataset_constructed=false).
Only runs with EXIT_CODE 0 and a training_summary.json are included; running jobs are listed under 'pending'."""
import json, glob, os, re
R = os.path.expanduser("~/BiUMamba")
COND = {"scratch": "scratch", "imagenet": "imagenet", "fractaldb60": "fractaldb60", "fractaldb1k_B_sub300": "fractaldb1k"}
out = {"acdc": {}, "synapse": {}, "busi": {}, "pending": []}

def jid(d):
    m = re.search(r"job(\d+)$", d) or re.search(r"_(\d+)$", d)
    return int(m.group(1)) if m else None

def exit_ok(d):
    try: return open(d + "/EXIT_CODE.txt").read().strip() == "0"
    except Exception: return None  # synapse FDB-60 baselines have no EXIT_CODE file in runs/*

def load(d):
    fs = glob.glob(d + "/**/training_summary.json", recursive=True)
    return json.load(open(fs[0])) if fs else None

def put(tab, key1, key2, seed, rec):
    tab.setdefault(key1, {}).setdefault(key2, {})[str(seed)] = rec

# ACDC (100/50/25 % labels): FDB-1k (A100) + same-A100 baselines (3407, 2026)
for d in sorted(glob.glob(R + "/finetune_fdb1k_prep_20261207/runs/acdc_*") + glob.glob(R + "/acdc_label_fraction_seeds_20261127/runs/*")):
    s = load(d)
    if not s or exit_ok(d) is not True:
        out["pending"].append(d.replace(R + "/", "")); continue
    gpu = s.get("cuda_device")
    if "A100" not in (gpu or ""): continue
    m = json.load(open(d + "/isolated_test/manifest.json"))["overall"]
    put(out["acdc"], str(s["label_fraction_percent"]), COND[s["condition"]], s["seed"], dict(
        job=jid(d), gpu=gpu, best_epoch=s["best_validation_epoch"], val_dice=s["best_validation_dice"], val_hd95_mm=s["best_validation_hd95_mm"],
        test_dice=m["mean_dice"], test_hd95_mm=m["mean_hd95_mm"], test_nsd_1mm=m["mean_nsd"]))

# Synapse (validation only)
for d in sorted(glob.glob(R + "/runs/synapse_transfer_*_hakusan_*") + glob.glob(R + "/finetune_fdb1k_prep_20261207/runs/synapse_transfer_*")):
    s = load(d)
    ok = exit_ok(d)
    if not s or ok is False or (ok is None and "finetune_fdb1k" in d):
        out["pending"].append(d.replace(R + "/", "")); continue
    gpu = s.get("cuda_device")
    if "A100" not in (gpu or ""): continue
    put(out["synapse"], "val", COND[s["condition"]], s["seed"], dict(job=jid(d), gpu=gpu, best_epoch=s["best_validation_epoch"],
        val_dice=s["best_validation_dice"], val_hd95_vox=s["best_validation_hd95_voxels"]))

# BUSI (validation only; test never constructed)
def busi(d, cond):
    s = load(d)
    if not s or exit_ok(d) is not True:
        out["pending"].append(d.replace(R + "/", "")); return
    assert s.get("test_dataset_constructed") is False
    h = json.load(open(d + "/training/validation_history.json"))
    v = [x for x in h if x["epoch"] == s["best_validation_epoch"]][0]["validation"]
    gpu = open(d + "/gpu_info.txt").read().split(",")[0].strip()
    put(out["busi"], "val", cond, s["seed"], dict(job=jid(d), gpu=gpu, best_epoch=s["best_validation_epoch"],
        val_dice=s["best_validation_lesion_positive_dice"], val_hd95_px=s["best_validation_lesion_positive_hd95_px"],
        benign_dice=v["per_class"]["benign"]["mean_dice"], malignant_dice=v["per_class"]["malignant"]["mean_dice"],
        n_pos=v["lesion_positive_count"], n_normal=v["normal_count"]))
for d in sorted(glob.glob(R + "/busi_e2_a100_matched_20261129/runs/*")): busi(d, "imagenet")
for d in sorted(glob.glob(R + "/finetune_fdb1k_prep_20261207/runs/busi_*")): busi(d, "fractaldb1k")
print(json.dumps(out, indent=1, sort_keys=True))
