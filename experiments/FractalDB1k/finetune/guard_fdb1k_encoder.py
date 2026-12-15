#!/usr/bin/env python3
"""Pre-training guard for FDB-1k finetune jobs (created 2026-12-07 JST for xuwen; CPU only, no training).

Run with cwd = the dataset repo (the same repo the trainer runs in). Checks that the FractalDB-1k encoder file
exists, loads with torch.load(map_location="cpu"), has the expected structure (key "model" with only
patch_embed.* / layers.* tensors, finite values, expected epoch/protocol), and that loading it into the dataset's
E2_modify_2 model with the trainer's OWN load_audited_initialization() reports exactly the same counts as the
FractalDB-60 checkpoint does for the same model (matched encoder tensors/parameters, per-stage counts, mirrored
decoder tensors/parameters), and that every source tensor was matched. Exit 75 on any failure (never falls back).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

KEYS = ["matched_encoder_tensors", "matched_encoder_parameters", "matched_encoder_stage_tensors",
        "mirrored_decoder_tensors", "mirrored_decoder_parameters"]
EXPECTED_FDB60 = {"matched_encoder_tensors": 117, "matched_encoder_parameters": 13752480,
                  "matched_encoder_stage_tensors": {"0": 29, "1": 29, "2": 29, "3": 26},
                  "mirrored_decoder_tensors": 91, "mirrored_decoder_parameters": 12088512}


def fail(msg):
    print(f"GUARD FAIL: {msg}", flush=True)
    sys.exit(75)


def build_model(dataset):
    from models.vmunet.vmunet import VMUNet
    if dataset == "synapse":
        from configs.config_setting_synapse import setting_config as config
        cfg = config.model_config
    elif dataset == "busi":
        from experiments.BUSI_v1_clean.config_busi_v1_clean import BUSIV1CleanConfig as config
        cfg = dict(config.model_config)
    elif dataset == "acdc":  # identical to train_acdc25.py
        cfg = dict(num_classes=4, input_channels=3, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1], drop_path_rate=0.2)
    else:
        fail(f"bad dataset {dataset}")
    return VMUNet(num_classes=cfg["num_classes"], input_channels=cfg["input_channels"], depths=cfg["depths"],
                  depths_decoder=cfg["depths_decoder"], drop_path_rate=cfg["drop_path_rate"], load_ckpt_path=None,
                  scan_fusion="grouped_2d_bidirectional_sum")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synapse", "acdc", "busi"], required=True)
    ap.add_argument("--trainer", type=Path, required=True, help="trainer file whose load_audited_initialization is used")
    ap.add_argument("--fdb1k", type=Path, required=True)
    ap.add_argument("--fdb60", type=Path, required=True)
    ap.add_argument("--expect-epoch", type=int, default=90)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd().resolve()))
    if not a.fdb1k.is_file():
        fail(f"missing FDB-1k encoder file {a.fdb1k}")
    try:
        ck = torch.load(a.fdb1k, map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        fail(f"torch.load failed for {a.fdb1k}: {exc!r}")
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict) or not ck["model"]:
        fail("checkpoint has no non-empty 'model' dict")
    sd = ck["model"]
    bad = [k for k in sd if not (k.startswith("patch_embed.") or k.startswith("layers."))]
    if bad:
        fail(f"non-encoder keys present: {bad[:5]}")
    nonfinite = [k for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
    if nonfinite:
        fail(f"non-finite tensors: {nonfinite[:5]}")
    if int(ck.get("epoch", -1)) != a.expect_epoch:
        fail(f"epoch={ck.get('epoch')} expected {a.expect_epoch}")
    if ck.get("protocol") != "fractaldb1k_official_v1":
        fail(f"protocol={ck.get('protocol')}")
    spec = importlib.util.spec_from_file_location("trainer_copy", a.trainer)
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    torch.manual_seed(0)
    rep60 = tr.load_audited_initialization(build_model(a.dataset), "fractaldb60", a.fdb60)
    torch.manual_seed(0)
    rep1k = tr.load_audited_initialization(build_model(a.dataset), "fractaldb1k_B_sub300", a.fdb1k)
    norm = lambda r: {k: json.loads(json.dumps(r[k])) for k in KEYS}
    n60, n1k = norm(rep60), norm(rep1k)
    result = {"dataset": a.dataset, "fdb1k": str(a.fdb1k), "fdb1k_epoch": ck.get("epoch"),
              "fdb1k_source_tensor_count": rep1k["source_tensor_count"], "fdb1k_audit": n1k,
              "fdb60_source_tensor_count": rep60["source_tensor_count"], "fdb60_audit": n60,
              "fdb60_expected_from_past_runs": EXPECTED_FDB60}
    ok = n60 == n1k and n60 == EXPECTED_FDB60 and rep1k["source_tensor_count"] == n1k["matched_encoder_tensors"]
    result["pass"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("GUARD " + json.dumps(result, sort_keys=True), flush=True)
    if not ok:
        fail("FDB-1k load counts differ from FDB-60 for the same model")
    print("GUARD OK", flush=True)


if __name__ == "__main__":
    main()
