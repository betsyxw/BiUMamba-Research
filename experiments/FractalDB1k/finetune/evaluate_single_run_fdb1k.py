#!/usr/bin/env python3
"""Isolated ACDC test evaluation of ONE validation-selected checkpoint.

Same frozen evaluator functions as offline_evaluate_label_fractions.py
(research/protocols/acdc_v1/offline_evaluate_and_visualize.py, sha256 d7d5e6b6...),
same isolated test list (sha256 043388a6...), Dice / HD95 mm / NSD@1 mm, macro over RV/MYO/LV.
Created 2026-11-27 for xuwen.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

EXPECTED_TEST_LIST_SHA256 = "043388a6f69f436e6a8084073b6a5216975912c2c3fc0a667bab2d195e4d1825"
EXPECTED_EVALUATOR_SHA256 = "d7d5e6b650c425d25c5d6cb526f754b087a423e3b027889c7adbaa3b98b6bdf8"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--condition", choices=["scratch", "imagenet", "fractaldb60", "fractaldb1k_B_sub300"], required=True)
    p.add_argument("--seed", type=int, choices=[42, 3407, 2026], required=True)
    p.add_argument("--fraction", type=int, choices=[25, 50, 100], required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--test-list", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--nsd-tolerance-mm", type=float, default=1.0)
    a = p.parse_args()
    sys.path.insert(0, str(a.repo_root))
    from research.protocols.acdc_v1.offline_evaluate_and_visualize import (
        build_model, evaluate_predictions, infer_model, load_test_volumes, sha256, write_csv)
    ev = a.repo_root / "research/protocols/acdc_v1/offline_evaluate_and_visualize.py"
    if sha256(ev) != EXPECTED_EVALUATOR_SHA256:
        raise SystemExit("Evaluator hash mismatch")
    if sha256(a.test_list) != EXPECTED_TEST_LIST_SHA256:
        raise SystemExit("Test list hash mismatch")
    ckpt = a.run_dir / "checkpoints" / "best_validation.pth"
    summ_path = a.run_dir / "training_summary.json"
    s = json.loads(summ_path.read_text())
    if (int(s["epochs"]) != 300 or int(s["seed"]) != a.seed or s["condition"] != a.condition
            or int(s["label_fraction_percent"]) != a.fraction or s["test_access_during_training"] is not False):
        raise SystemExit(f"Unexpected training summary {summ_path}")
    if a.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite {a.output_dir}")
    a.output_dir.mkdir(parents=True)
    volumes = load_test_volumes(a.data_root, a.test_list)
    model, checkpoint = build_model("grouped_2d_bidirectional_sum", ckpt)
    predictions, inference = infer_model(model, volumes, a.batch_size)
    records, per_organ, overall = evaluate_predictions(predictions, volumes, a.nsd_tolerance_mm)
    row = {
        "label_fraction_percent": a.fraction, "condition": a.condition, "seed": a.seed,
        "best_validation_epoch": int(checkpoint["epoch"]),
        "best_validation_dice": float(checkpoint["validation_dice"]),
        "best_validation_hd95_mm": float(checkpoint["validation_hd95_mm"]),
        "test_mean_dice": overall["mean_dice"], "test_mean_hd95_mm": overall["mean_hd95_mm"],
        "test_mean_nsd_at_1mm": overall["mean_nsd"],
        "total_training_hours": s["total_training_and_validation_seconds"] / 3600.0,
        "mean_epoch_seconds": s["mean_epoch_total_seconds"],
        "peak_gpu_allocated_gib": s["peak_gpu_allocated_bytes"] / 1024.0**3,
        "parameter_count": s["parameter_count"], "cuda_device_training": s.get("cuda_device"),
        "inference_ms_per_slice": inference["milliseconds_per_slice"],
    }
    write_csv(a.output_dir / "overall.csv", [row], list(row))
    write_csv(a.output_dir / "per_organ.csv",
              [{"organ": k, **v} for k, v in per_organ.items()], ["organ", "dice", "hd95_mm", "nsd", "volume_count"])
    write_csv(a.output_dir / "per_volume_per_organ.csv", records,
              ["volume_id", "patient", "phase", "organ_label", "organ", "dice", "hd95_mm", "nsd"])
    (a.output_dir / "manifest.json").write_text(json.dumps({
        "checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt), "training_summary_sha256": sha256(summ_path),
        "evaluator_sha256": EXPECTED_EVALUATOR_SHA256, "test_list_sha256": EXPECTED_TEST_LIST_SHA256,
        "test_volume_count": len(volumes), "nsd_tolerance_mm": a.nsd_tolerance_mm,
        "gpu": torch.cuda.get_device_name(0), "overall": overall, "per_organ": per_organ, "inference": inference,
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
