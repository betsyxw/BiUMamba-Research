#!/usr/bin/env python3
"""Seed-parameterized copy of offline_evaluate_label_fractions.py (ACDC 25% only).

Same frozen evaluator functions (research/protocols/acdc_v1/offline_evaluate_and_visualize.py,
sha256 d7d5e6b6...), same isolated test list (sha256 043388a6...), same metrics
(Dice, HD95 mm, NSD@1 mm), same macro averaging. The only change versus the
original is that runs are read from a checkpoint root laid out as
<condition>_seed<seed>/best_validation.pth and the seed is a parameter
(original refuses any seed other than 42).
Created 2026-11-27 for xuwen; does not modify any existing file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

EXPECTED_TEST_LIST_SHA256 = "043388a6f69f436e6a8084073b6a5216975912c2c3fc0a667bab2d195e4d1825"
EXPECTED_EVALUATOR_SHA256 = "d7d5e6b650c425d25c5d6cb526f754b087a423e3b027889c7adbaa3b98b6bdf8"
CONDITIONS = ("scratch", "imagenet", "fractaldb60")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--test-list", type=Path, required=True)
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", choices=[42, 3407, 2026], required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--nsd-tolerance-mm", type=float, default=1.0)
    p.add_argument("--dry-check", action="store_true", help="verify inputs only; no CUDA")
    args = p.parse_args()

    sys.path.insert(0, str(args.repo_root))
    evaluator_path = args.repo_root / "research/protocols/acdc_v1/offline_evaluate_and_visualize.py"
    from research.protocols.acdc_v1.offline_evaluate_and_visualize import (
        build_model, evaluate_predictions, infer_model, load_test_volumes, sha256, write_csv,
    )
    if sha256(evaluator_path) != EXPECTED_EVALUATOR_SHA256:
        raise SystemExit(f"Evaluator hash mismatch: {evaluator_path}")
    if sha256(args.test_list) != EXPECTED_TEST_LIST_SHA256:
        raise SystemExit(f"Test list hash mismatch: {args.test_list}")

    runs = []
    for seed in args.seeds:
        for condition in CONDITIONS:
            run_dir = args.checkpoint_root / f"{condition}_seed{seed}"
            ckpt = run_dir / "best_validation.pth"
            summ = run_dir / "training_summary.json"
            sums = run_dir / "SHA256SUMS.txt"
            for f in (ckpt, summ, sums):
                if not f.is_file():
                    raise SystemExit(f"Missing {f}")
            expected = [l.split()[0] for l in sums.read_text().splitlines() if l.strip().endswith("best_validation.pth")]
            actual = sha256(ckpt)
            if expected != [actual]:
                raise SystemExit(f"Checkpoint hash mismatch {ckpt}: {expected} vs {actual}")
            s = json.loads(summ.read_text())
            if (int(s["epochs"]) != 300 or int(s["seed"]) != seed or s["condition"] != condition
                    or int(s.get("label_fraction_percent", -1)) != 25 or s["test_access_during_training"] is not False):
                raise SystemExit(f"Unexpected training summary: {summ}")
            runs.append((seed, condition, run_dir, ckpt, summ, actual, s))
    print(f"Inputs verified: {len(runs)} runs, test list and evaluator hashes OK", flush=True)
    if args.dry_check:
        for seed, condition, run_dir, ckpt, *_ in runs:
            c = torch.load(ckpt, map_location="cpu")
            print(seed, condition, "keys:", sorted(k for k in c if k != "model_state_dict"),
                  "epoch", c.get("epoch"), "val_dice", c.get("validation_dice"), flush=True)
        return

    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    volumes = load_test_volumes(args.data_root, args.test_list)
    overall_rows, organ_rows, manifest_runs = [], [], {}
    for seed, condition, run_dir, ckpt, summ, ckpt_sha, summary in runs:
        model, checkpoint = build_model("grouped_2d_bidirectional_sum", ckpt)
        predictions, inference = infer_model(model, volumes, args.batch_size)
        records, per_organ, overall = evaluate_predictions(predictions, volumes, args.nsd_tolerance_mm)
        del model, predictions
        torch.cuda.empty_cache()
        key = f"25pct_{condition}_seed{seed}"
        row = {
            "label_fraction_percent": 25, "condition": condition, "seed": seed,
            "best_validation_epoch": int(checkpoint["epoch"]),
            "best_validation_dice": float(checkpoint["validation_dice"]),
            "best_validation_hd95_mm": float(checkpoint["validation_hd95_mm"]),
            "test_mean_dice": overall["mean_dice"],
            "test_mean_hd95_mm": overall["mean_hd95_mm"],
            "test_mean_nsd_at_1mm": overall["mean_nsd"],
            "total_training_hours": summary["total_training_and_validation_seconds"] / 3600.0,
            "mean_epoch_seconds": summary["mean_epoch_total_seconds"],
            "peak_gpu_allocated_gib": summary["peak_gpu_allocated_bytes"] / 1024.0**3,
            "parameter_count": summary["parameter_count"],
            "inference_ms_per_slice": inference["milliseconds_per_slice"],
        }
        overall_rows.append(row)
        for organ, values in per_organ.items():
            organ_rows.append({"label_fraction_percent": 25, "condition": condition, "seed": seed, "organ": organ, **values})
        write_csv(args.output_dir / f"{key}_per_volume_per_organ.csv", records,
                  ["volume_id", "patient", "phase", "organ_label", "organ", "dice", "hd95_mm", "nsd"])
        manifest_runs[key] = {"checkpoint": str(ckpt), "checkpoint_sha256": ckpt_sha,
                              "training_summary_sha256": sha256(summ), "strict_checkpoint_load": True,
                              "overall": overall, "per_organ": per_organ, "inference": inference}
        print(json.dumps(row), flush=True)
    write_csv(args.output_dir / "ACDC25_SEEDS_OVERALL.csv", overall_rows, list(overall_rows[0]))
    write_csv(args.output_dir / "ACDC25_SEEDS_PER_ORGAN.csv", organ_rows,
              ["label_fraction_percent", "condition", "seed", "organ", "dice", "hd95_mm", "nsd", "volume_count"])
    manifest = {
        "protocol": "acdc_fractaldb60_25pct_additional_seeds_isolated_test",
        "checkpoint_selection": "Maximum validation Dice; minimum validation HD95 tie-breaker; test never used.",
        "evaluator": str(evaluator_path), "evaluator_sha256": EXPECTED_EVALUATOR_SHA256,
        "test_list": str(args.test_list), "test_list_sha256": EXPECTED_TEST_LIST_SHA256,
        "test_patient_count": 20, "test_volume_count": len(volumes),
        "nsd_tolerance_mm": args.nsd_tolerance_mm, "gpu": torch.cuda.get_device_name(0),
        "note": "seed-42 runs not re-evaluated here (checkpoints not on HAKUSAN); seed-42 values come from the RunPod isolated-test CSV.",
        "runs": manifest_runs,
    }
    (args.output_dir / "ACDC25_SEEDS_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
