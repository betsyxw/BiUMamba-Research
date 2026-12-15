#!/usr/bin/env python3
"""FractalDB-1k pre-training of the downstream-compatible VMamba encoder, with per-epoch checkpoint + exact resume.

Derived from us_fractaldb100_a1a2_300ep_20261129/pretrain_fractaldb100.py (which derives from pretrain_fractaldb60.py).
UNCHANGED vs the FDB-60/100 script: encoder (VSSM depths [2,2,2,2], scan_fusion=original, drop_path 0.2), gray->3ch,
RandomResizedCrop(224, scale 0.7-1.0), HorizontalFlip, batch 64, AdamW lr 1e-3 wd 1e-2, CosineAnnealingLR(eta_min 1e-5, per-epoch step),
fp32 (no AMP / no GradScaler), seed 42, CrossEntropy, encoder-only final checkpoint dict {"model","epoch",...}.
CHANGED (needed for resume; none changes the training objective):
  1. class/image counts are arguments (--num-classes, --expect-per-class, --per-class, --select-seed) instead of hard-coded 100/100000.
  2. cosine T_max = TOTAL planned --epochs; the scheduler state is saved/restored, so segments are equivalent to one run.
  3. randomness is made a pure function of (seed, epoch, sample index): shuffle order, per-sample augmentation, and the main-process
     RNG (drop-path) are re-seeded at the start of every epoch. Workers are NOT persistent. (The original used one global RNG stream.)
  4. every epoch: full state (model incl. head, optimizer, scheduler, RNG states, history, config) -> latest_resume.pth (atomic, previous kept
     as latest_resume.prev.pth). Re-running the same command resumes automatically; config mismatch -> hard error.
  5. --time-budget-sec: after an epoch, stop cleanly (exit 0, INCOMPLETE_NEEDS_RESUME.txt) if the next epoch would not fit.
Test-only options: --device cpu, --arch stub, --crop, --stop-after-epochs (never used in real runs).
v1v3 copy (2026-12-05 JST, Betsy t119u): adds --variant {V0,V1,V3}; V0 (default) = original behaviour, original config dict.
  V1 = per-step linear warmup over the first 100 optimizer steps, lr = cosine_lr * min(1, (step+1)/100), plus clip_grad_norm_(all params, 1.0).
  V3 = transforms.Normalize([0.34]*3, [0.13]*3) after ToTensor (all 3 identical gray channels).
  Same logic as probe_collapse_20261202/probe_collapse.py. global_step is saved in the resume checkpoint and checked on resume.
  Extra test-only option: --trace-steps N (prints lr / clip / input stats for the first N steps).
v1v3b copy (2026-12-05 JST, Betsy card 21:04): V3 constants are now --norm-mean/--norm-std, default 0.10/0.14 (measured on the FDB-1k training subset;
  0.34/0.13 in v1v3 came from a1a2-100). They apply to V3 only. V0/V1 are unchanged. The constants are written to run_config.json.
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import datasets, transforms

# v1v3: variant table (ported from probe_collapse.py; V2 not included)
VARIANTS = {"V0": dict(warmup=0, clip=0.0, norm=False), "V1": dict(warmup=100, clip=1.0, norm=False), "V3": dict(warmup=0, clip=0.0, norm=True)}
NORM_MEAN, NORM_STD = 0.10, 0.14   # v1v3b: FDB-1k measured defaults (v1v3: 0.34, 0.13)


def sha256(path: Path):
    d = hashlib.sha256()
    with path.open("rb") as h:
        for c in iter(lambda: h.read(1 << 20), b""):
            d.update(c)
    return d.hexdigest()


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class VMambaEncoderClassifier(nn.Module):
    """Classification wrapper containing only the encoder used downstream (identical to the FDB-60/100 script)."""

    def __init__(self, num_classes: int):
        super().__init__()
        from models.vmunet.vmamba import VSSM

        source = VSSM(in_chans=3, num_classes=num_classes, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
                      drop_path_rate=0.2, scan_fusion="original")
        self.patch_embed = source.patch_embed
        self.pos_drop = source.pos_drop
        self.layers = source.layers
        self.norm = nn.LayerNorm(source.num_features)
        self.head = nn.Linear(source.num_features, num_classes)

    def forward(self, x):
        x = self.pos_drop(self.patch_embed(x))
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x.mean(dim=(1, 2)))
        return self.head(x)

    def encoder_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith("patch_embed.") or k.startswith("layers.")}


class StubClassifier(nn.Module):
    """TEST ONLY (CPU): tiny model with dropout so that RNG restoration is exercised."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, 3, stride=2)
        self.layers = nn.Sequential(nn.Conv2d(8, 8, 1))
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(8, num_classes)

    def forward(self, x):
        x = torch.relu(self.layers(torch.relu(self.patch_embed(x)))).mean(dim=(2, 3))
        return self.head(self.drop(x))

    def encoder_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith("patch_embed.") or k.startswith("layers.")}


def select_per_class(samples, num_classes, per_class, expect_per_class, select_seed):
    """samples: ImageFolder .samples (sorted by class then path). Returns (indices, class_counts).
    per_class == 0 -> all images (each class must have exactly expect_per_class).
    per_class  > 0 -> sorted(random.Random(f"{select_seed}:{class_name}").sample(range(n_class), per_class)) (same rule as the converter)."""
    by = {}
    for i, (_, y) in enumerate(samples):
        by.setdefault(y, []).append(i)
    if len(by) != num_classes:
        raise ValueError(f"Expected {num_classes} classes, found {len(by)}")
    out = []
    for y in sorted(by):
        ids = by[y]
        if expect_per_class and len(ids) != expect_per_class:
            raise ValueError(f"class {y} has {len(ids)} images, expected {expect_per_class}")
        if per_class:
            if per_class > len(ids):
                raise ValueError(f"per-class {per_class} > available {len(ids)}")
            cname = Path(samples[ids[0]][0]).parent.name
            pick = sorted(random.Random(f"{select_seed}:{cname}").sample(range(len(ids)), per_class))
            ids = [ids[j] for j in pick]
        out.extend(ids)
    return out


class SeededView(Dataset):
    """Subset view whose augmentation randomness depends only on (seed, epoch, position) -> resume-exact, worker-count independent."""

    def __init__(self, base, indices, seed):
        self.base, self.indices, self.seed, self.epoch = base, list(indices), seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        s = (self.seed * 1000003 + self.epoch * 10000019 + pos * 7919 + 12345) % (2**31 - 1)
        # save/restore the global RNGs so that num_workers=0 (augmentation runs in the main process) does not disturb the model's RNG stream
        st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        item = self.base[self.indices[pos]]
        random.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2])
        return item


class EpochPerm(Sampler):
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000003 + self.epoch * 7919 + 1)
        return iter(torch.randperm(self.n, generator=g).tolist())

    def __len__(self):
        return self.n


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as h:
        os.fsync(h.fileno())
    if path.exists():
        os.replace(path, path.with_name(path.stem + ".prev" + path.suffix))
    os.replace(tmp, path)


def torch_load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False)   # torch >= 1.13/2.x
    except TypeError:
        return torch.load(p, map_location="cpu")


def load_resume(work_dir: Path):
    found = False
    for name in ("latest_resume.pth", "latest_resume.prev.pth"):
        p = work_dir / name
        if p.exists():
            found = True
            try:
                return torch_load(p), p
            except Exception as e:  # corrupt/truncated -> try previous
                print(f"WARNING: cannot read {p}: {str(e)[:200]}", flush=True)
    if found:
        raise RuntimeError("resume files exist but none is readable; refusing to restart from scratch silently")
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, required=True, help="TOTAL planned epochs (cosine T_max); identical for every segment")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-classes", type=int, default=1000)
    ap.add_argument("--expect-per-class", type=int, default=1000, help="required images per class in --data-root (0 = no check)")
    ap.add_argument("--per-class", type=int, default=0, help="0 = use all; N = seeded subset of N per class")
    ap.add_argument("--select-seed", type=int, default=42)
    ap.add_argument("--time-budget-sec", type=float, default=0.0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--arch", default="vmamba", choices=["vmamba", "stub"])
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--stop-after-epochs", type=int, default=0, help="TEST ONLY: simulate a killed segment")
    ap.add_argument("--variant", default="V0", choices=sorted(VARIANTS), help="V0 = original (default), V1 = warmup100+clip1.0, V3 = input norm")
    ap.add_argument("--trace-steps", type=int, default=0, help="TEST ONLY: print lr/clip/input stats for the first N optimizer steps")
    ap.add_argument("--norm-mean", type=float, default=NORM_MEAN, help="V3 only: input mean")
    ap.add_argument("--norm-std", type=float, default=NORM_STD, help="V3 only: input std")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    sys.path.insert(0, str(Path.cwd().resolve()))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    final_path = args.work_dir / f"fractaldb1k_vmamba_encoder_epoch{args.epochs}.pth"
    if final_path.exists():
        print(f"Final checkpoint already exists: {final_path} -> nothing to do", flush=True)
        return
    marker = args.work_dir / "INCOMPLETE_NEEDS_RESUME.txt"
    if marker.exists():
        marker.unlink()

    transform = transforms.Compose([transforms.Grayscale(num_output_channels=3), transforms.RandomResizedCrop(args.crop, scale=(0.7, 1.0)),
                                    transforms.RandomHorizontalFlip(), transforms.ToTensor()]
                                   + ([transforms.Normalize([args.norm_mean] * 3, [args.norm_std] * 3)] if VARIANTS[args.variant]["norm"] else []))
    base = datasets.ImageFolder(str(args.data_root), transform=transform)
    full_count = len(base)
    indices = select_per_class(base.samples, args.num_classes, args.per_class, args.expect_per_class, args.select_seed)
    sel_hash = hashlib.sha256("\n".join(str(Path(base.samples[i][0]).relative_to(args.data_root)) for i in indices).encode()).hexdigest()
    config = dict(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, num_classes=args.num_classes, per_class=args.per_class,
                  select_seed=args.select_seed, used_samples=len(indices), selection_sha256=sel_hash, arch=args.arch, crop=args.crop)
    vcfg = VARIANTS[args.variant]
    if args.variant != "V0":   # V0 keeps the original config dict exactly (resume-compatible with original runs)
        config.update(variant=args.variant, warmup_steps=vcfg["warmup"], clip_grad_norm=vcfg["clip"],
                      input_norm_mean_std=([args.norm_mean, args.norm_std] if vcfg["norm"] else None),
                      variant_source="us_fractaldb100_a1a2_300ep_20261129/probe_collapse_20261202/probe_collapse.py")
    view = SeededView(base, indices, args.seed)
    sampler = EpochPerm(len(view), args.seed)
    dev = torch.device(args.device)
    loader = DataLoader(view, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                        pin_memory=(args.device == "cuda"), persistent_workers=False)

    set_seed(args.seed)
    model = (VMambaEncoderClassifier if args.arch == "vmamba" else StubClassifier)(args.num_classes).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    history, start_epoch = [], 1
    global_step = 0

    ck, ck_path = load_resume(args.work_dir)
    if ck is not None:
        if ck["config"] != config:
            raise ValueError(f"Resume config mismatch.\nsaved={ck['config']}\nnow  ={config}")
        model.load_state_dict(ck["model_full"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        history = ck["history"]; start_epoch = ck["epoch"] + 1
        global_step = ck.get("global_step", (start_epoch - 1) * len(loader))
        if global_step != (start_epoch - 1) * len(loader):
            raise ValueError(f"resume global_step {global_step} != {(start_epoch - 1) * len(loader)}")
        random.setstate(ck["rng"]["python"]); np.random.set_state(ck["rng"]["numpy"]); torch.set_rng_state(ck["rng"]["torch"])
        if args.device == "cuda" and ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        print(f"RESUMED from {ck_path} at epoch {start_epoch}/{args.epochs}", flush=True)
    else:
        print(f"FRESH start: {len(view)} images ({full_count} in root), {args.num_classes} classes, epochs={args.epochs}", flush=True)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    (args.work_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print("VARIANT " + json.dumps({"variant": args.variant, **vcfg, "norm_mean_std": [args.norm_mean, args.norm_std] if vcfg["norm"] else None,
                                   "global_step": global_step}, sort_keys=True), flush=True)

    seg_started = time.perf_counter()
    last_epoch_sec = 0.0
    done_this_segment = 0
    for epoch in range(start_epoch, args.epochs + 1):
        view.set_epoch(epoch); sampler.set_epoch(epoch)
        s = args.seed * 1000003 + epoch * 7919 + 99          # main-process RNG (drop-path/dropout) is a function of the epoch
        random.seed(s); np.random.seed(s % (2**32)); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        model.train()
        t0 = time.perf_counter(); loss_total = 0.0; correct = 0; seen = 0
        sched_lrs = [g["lr"] for g in optimizer.param_groups]   # value set by the per-epoch cosine
        for images, labels in loader:
            images = images.to(dev, non_blocking=True); labels = labels.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if vcfg["warmup"]:
                f = min(1.0, (global_step + 1) / vcfg["warmup"])   # same form as probe_collapse.py
                for g, b in zip(optimizer.param_groups, sched_lrs):
                    g["lr"] = b * f
            logits = model(images); loss = criterion(logits, labels); loss.backward()
            gn = None
            if vcfg["clip"] > 0:
                gn = float(nn.utils.clip_grad_norm_(model.parameters(), vcfg["clip"]))
            if args.trace_steps and global_step < args.trace_steps:
                print("TRACE " + json.dumps({"global_step": global_step, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "clip_called": gn is not None,
                                             "grad_norm_before_clip": gn, "x_mean": float(images.mean()), "x_std": float(images.std())}), flush=True)
            optimizer.step(); global_step += 1
            n = labels.numel(); loss_total += float(loss.detach()) * n; correct += int((logits.argmax(1) == labels).sum()); seen += n
        if vcfg["warmup"]:
            for g, b in zip(optimizer.param_groups, sched_lrs):
                g["lr"] = b   # the cosine always sees its own value, so after warmup the schedule is unchanged
        scheduler.step()
        last_epoch_sec = time.perf_counter() - t0
        rec = {"epoch": epoch, "loss": loss_total / seen, "accuracy": correct / seen, "learning_rate": optimizer.param_groups[0]["lr"],
               "seconds": last_epoch_sec, "img_per_sec": seen / last_epoch_sec}
        history.append(rec)
        (args.work_dir / "pretraining_history.json").write_text(json.dumps(history, indent=2) + "\n")
        atomic_save({"model_full": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch,
                     "history": history, "config": config, "scaler": None, "global_step": global_step, "variant": args.variant,
                     "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                             "cuda": torch.cuda.get_rng_state_all() if args.device == "cuda" else None}},
                    args.work_dir / "latest_resume.pth")
        print(json.dumps(rec, sort_keys=True), flush=True)
        done_this_segment += 1
        remaining = args.epochs - epoch
        if remaining and args.stop_after_epochs and done_this_segment >= args.stop_after_epochs:
            print("TEST stop-after-epochs reached", flush=True); return
        if remaining and args.time_budget_sec:
            elapsed = time.perf_counter() - seg_started
            if elapsed + 1.15 * last_epoch_sec > args.time_budget_sec:
                marker.write_text(f"stopped cleanly after epoch {epoch}/{args.epochs}; elapsed {elapsed:.0f}s; re-run the same command (RESUME_JOB=<first job id>)\n")
                print(f"TIME BUDGET: stopping after epoch {epoch}; resume needed", flush=True); return

    ckpt = {"model": model.encoder_state_dict(), "epoch": args.epochs, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "protocol": "fractaldb1k_official_v1", "source_dataset": "FractalDB-1k (official, 256px gray)" }
    torch.save(ckpt, final_path)
    summary = {"protocol": "fractaldb1k_official_v1", "variant": args.variant, "global_step": global_step, "seed": args.seed, "epochs": args.epochs, "config": config,
               "full_dataset_sample_count": full_count, "used_sample_count": len(view), "classes": args.num_classes,
               "sum_epoch_seconds": sum(h["seconds"] for h in history), "checkpoint": str(final_path), "checkpoint_sha256": sha256(final_path),
               "final_loss": history[-1]["loss"], "final_accuracy": history[-1]["accuracy"], "torch_version": torch.__version__,
               "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
               "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"}
    (args.work_dir / "pretraining_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
