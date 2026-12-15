#!/usr/bin/env python3
"""Controlled Synapse transfer-initialization experiment for E2_modify_2.

Only the initialization source changes among scratch, ImageNet, and
FractalDB-60. The frozen synapse_v2 split and validation-only checkpoint
selection are reused. The isolated test set is never constructed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_key(key: str) -> str:
    for prefix in ("module.", "vmunet.", "backbone."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def load_audited_initialization(model, condition: str, checkpoint_path: Path | None):
    if condition == "scratch":
        return {
            "condition": condition,
            "checkpoint": None,
            "matched_encoder_tensors": 0,
            "matched_encoder_parameters": 0,
            "mirrored_decoder_tensors": 0,
            "mirrored_decoder_parameters": 0,
        }
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing {condition} checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    source = {normalize_key(key): value for key, value in source.items()}
    target = model.vmunet.state_dict()
    matched = {
        key: value
        for key, value in source.items()
        if (key.startswith("patch_embed.") or key.startswith("layers."))
        and key in target
        and target[key].shape == value.shape
    }
    stage_counts = {
        str(stage): sum(key.startswith(f"layers.{stage}.") for key in matched)
        for stage in range(4)
    }
    if not matched or any(count == 0 for count in stage_counts.values()):
        raise RuntimeError(f"Incomplete {condition} encoder load: stages={stage_counts}")
    target.update(matched)

    mirrored = {}
    layer_map = {
        "layers.0": "layers_up.3",
        "layers.1": "layers_up.2",
        "layers.2": "layers_up.1",
        "layers.3": "layers_up.0",
    }
    for key, value in matched.items():
        for source_prefix, target_prefix in layer_map.items():
            if key.startswith(source_prefix):
                candidate = key.replace(source_prefix, target_prefix, 1)
                if candidate in target and target[candidate].shape == value.shape:
                    mirrored[candidate] = value
                break
    target.update(mirrored)
    model.vmunet.load_state_dict(target, strict=True)
    return {
        "condition": condition,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "source_tensor_count": len(source),
        "matched_encoder_tensors": len(matched),
        "matched_encoder_parameters": sum(value.numel() for value in matched.values()),
        "matched_encoder_stage_tensors": stage_counts,
        "mirrored_decoder_tensors": len(mirrored),
        "mirrored_decoder_parameters": sum(value.numel() for value in mirrored.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["scratch", "imagenet", "fractaldb60", "fractaldb1k_B_sub300"], required=True)
    parser.add_argument("--epochs", type=int, choices=[300], default=300)
    parser.add_argument("--seed", type=int, choices=[42, 3407, 2026], default=42)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--train-npz", type=Path, default=Path("data/Synapse/train_npz"))
    parser.add_argument("--protocol-dir", type=Path, default=Path("research/protocols/synapse_v2"))
    parser.add_argument("--imagenet-checkpoint", type=Path)
    parser.add_argument("--fractaldb60-checkpoint", type=Path)
    parser.add_argument("--fractaldb1k-checkpoint", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    sys.path.insert(0, str(repo_root))
    from configs.config_setting_synapse import setting_config as config
    from engine_synapse import train_one_epoch
    from experiments.E2_modify_2_synapse_v2.checkpointing import ValidationCheckpointSelector
    from experiments.E2_modify_2_synapse_v2.dataset_synapse_v2 import SynapseSlicesV2
    from experiments.E2_modify_2_synapse_v2.validation import evaluate_validation
    from models.vmunet.vmunet import VMUNet
    from utils import get_logger, get_optimizer, get_scheduler, set_seed

    config.seed = args.seed
    config.epochs = args.epochs
    config.val_interval = 1
    config.work_dir = str(args.work_dir) + "/"
    set_seed(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=False)

    model_cfg = config.model_config
    model = VMUNet(
        num_classes=model_cfg["num_classes"],
        input_channels=model_cfg["input_channels"],
        depths=model_cfg["depths"],
        depths_decoder=model_cfg["depths_decoder"],
        drop_path_rate=model_cfg["drop_path_rate"],
        load_ckpt_path=None,
        scan_fusion="grouped_2d_bidirectional_sum",
    )
    source_path = {
        "scratch": None,
        "imagenet": args.imagenet_checkpoint,
        "fractaldb60": args.fractaldb60_checkpoint,
        "fractaldb1k_B_sub300": args.fractaldb1k_checkpoint,
    }[args.condition]
    initialization_audit = load_audited_initialization(model, args.condition, source_path)
    (args.work_dir / "initialization_audit.json").write_text(
        json.dumps(initialization_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.audit_only:
        print(json.dumps(initialization_audit, indent=2, sort_keys=True))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")

    checkpoint_dir = args.work_dir / "checkpoints"
    checkpoint_dir.mkdir()
    logger = get_logger(f"synapse_transfer_{args.condition}_seed{args.seed}", str(args.work_dir / "log"))

    train_dataset = SynapseSlicesV2(args.train_npz, args.protocol_dir, "train")
    val_dataset = SynapseSlicesV2(args.train_npz, args.protocol_dir, "validation")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
    )

    model = torch.nn.DataParallel(model.cuda(), device_ids=[0], output_device=0)
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()

    controlled_files = [
        args.protocol_dir / "TRAINING_CONFIG.json",
        args.protocol_dir / "SEEDS.txt",
        args.protocol_dir / "frozen_augmentation.py",
        args.protocol_dir / "splits" / "train_cases.txt",
        args.protocol_dir / "splits" / "validation_cases.txt",
        args.protocol_dir / "splits" / "test_cases.txt",
    ]
    protocol_hashes = {str(path): sha256(path) for path in controlled_files}
    selector = ValidationCheckpointSelector(checkpoint_dir / "best_validation.pth")
    history = []
    torch.cuda.reset_peak_memory_stats()
    started_unix = time.time()
    started_perf = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        training_started = time.perf_counter()
        loss = train_one_epoch(
            train_loader,
            model,
            config.criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler,
        )
        training_seconds = time.perf_counter() - training_started
        validation_started = time.perf_counter()
        val_dice, val_hd95, per_organ = evaluate_validation(model, val_loader, config.num_classes)
        validation_seconds = time.perf_counter() - validation_started
        improved = selector.update(
            epoch=epoch,
            dice=val_dice,
            hd95=val_hd95,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            protocol_hashes=protocol_hashes,
        )
        record = {
            "epoch": epoch,
            "training_loss": float(loss),
            "validation_dice": val_dice,
            "validation_hd95_voxels": val_hd95,
            "checkpoint_updated": improved,
            "per_organ": per_organ,
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "epoch_total_seconds": time.perf_counter() - epoch_started,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        history.append(record)
        logger.info("synapse_transfer_validation " + json.dumps(record, sort_keys=True))
        (args.work_dir / "validation_history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        torch.save(
            {
                "epoch": epoch,
                "condition": args.condition,
                "model_state_dict": model.module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "protocol_hashes": protocol_hashes,
                "initialization_audit": initialization_audit,
            },
            checkpoint_dir / "latest_resume.pth",
        )

    os.replace(checkpoint_dir / "latest_resume.pth", checkpoint_dir / f"final_epoch_{args.epochs}.pth")
    summary = {
        "protocol": "synapse_transfer_initialization_v1",
        "model_reference": "E2_modify_2_grouped_2d_bidirectional_sum",
        "condition": args.condition,
        "seed": args.seed,
        "experiment_role": "exploratory_single_seed_transfer_initialization_comparison",
        "epochs": args.epochs,
        "best_validation_epoch": selector.best_epoch,
        "best_validation_dice": selector.best_dice,
        "best_validation_hd95_voxels": selector.best_hd95,
        "test_access_during_training": False,
        "initialization_audit": initialization_audit,
        "protocol_hashes": protocol_hashes,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "run_started_unix": started_unix,
        "total_training_and_validation_seconds": time.perf_counter() - started_perf,
        "mean_epoch_total_seconds": sum(item["epoch_total_seconds"] for item in history) / len(history),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        "cuda_device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }
    (args.work_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
