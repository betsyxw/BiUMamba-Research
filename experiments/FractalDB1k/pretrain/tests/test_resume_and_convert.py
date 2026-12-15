#!/usr/bin/env python3
"""CPU tests on SYNTHETIC data (box only): (1) resume equivalence, (2) converter vs pretrain-time subset rule, (3) safety checks."""
import json, shutil, subprocess, sys, os
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
T = Path("/tmp/fdb1k_test"); shutil.rmtree(T, ignore_errors=True); T.mkdir()
rng = np.random.default_rng(0)

# synthetic "official" data: 6 classes x 20 images, 90x90 RGB gray-valued patches (stands in for 362 px)
raw = T / "raw"
for c in range(6):
    d = raw / f"{c:05d}"; d.mkdir(parents=True)
    for k in range(20):
        a = (rng.random((90, 90)) > 0.9).astype(np.uint8) * 127
        Image.fromarray(np.stack([a, a, a], -1)).save(d / f"{c:05d}_{k % 4:02d}_count_{k // 4}_flip{k % 4}.png")

def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit(f"FAILED: {cmd[:6]}")
    return r

CONV = str(ROOT / "convert_fractaldb1k_256.py")
# (2a) full conversion to 64 px (size is a parameter; real run uses 256), 2 shards
full = T / "full"
for sh in ("0/2", "1/2"):
    run([PY, CONV, "--src", str(raw), "--out", str(full), "--size", "64", "--shard", sh, "--max-classes", "6"])
imgs = sorted(full.glob("*/*.png")); assert len(imgs) == 120, len(imgs)
im = Image.open(imgs[0]); assert im.size == (64, 64) and im.mode == "L", (im.size, im.mode)
shutil.move(str(full / "manifests"), str(T / "manifests_full"))
# (2b) subset conversion directly (per-class 7, seed 42) vs pretrain-time selection on the full conversion
sub = T / "sub"
for sh in ("0/2", "1/2"):
    run([PY, CONV, "--src", str(raw), "--out", str(sub), "--size", "64", "--shard", sh, "--max-classes", "6", "--per-class", "7"])
shutil.move(str(sub / "manifests"), str(T / "manifests_sub"))
sys.path.insert(0, str(ROOT))
import pretrain_fractaldb1k_resume as P
from torchvision import datasets
base = datasets.ImageFolder(str(full))
idx = P.select_per_class(base.samples, 6, 7, 20, 42)
a = sorted(str(Path(base.samples[i][0]).relative_to(full)) for i in idx)
b = sorted(str(p.relative_to(sub)) for p in sub.glob("*/*.png"))
assert a == b and len(a) == 42, "subset rule differs between converter and pretrain script"
print("TEST 2 OK: converter subset == pretrain-time subset (42 files); converted size/mode OK")
# determinism of conversion
full2 = T / "full2"
for sh in ("0/2", "1/2"):
    run([PY, CONV, "--src", str(raw), "--out", str(full2), "--size", "64", "--shard", sh, "--max-classes", "6"])
assert all((x.read_bytes() == (full2 / x.relative_to(full)).read_bytes()) for x in imgs)
print("TEST 2b OK: conversion byte-deterministic")

# (1) resume equivalence
SC = str(ROOT / "pretrain_fractaldb1k_resume.py")
common = ["--data-root", str(full), "--epochs", "4", "--batch-size", "8", "--seed", "42", "--num-classes", "6", "--expect-per-class", "20",
          "--per-class", "12", "--select-seed", "42", "--device", "cpu", "--arch", "stub", "--crop", "32"]
def final(wd):
    return P.torch_load(Path(wd) / "fractaldb1k_vmamba_encoder_epoch4.pth")
def same(c1, c2):
    return all(torch.equal(c1["model"][k], c2["model"][k]) for k in c1["model"]) and c1["model"].keys() == c2["model"].keys()
run([PY, SC, "--work-dir", str(T / "w_straight"), "--num-workers", "0"] + common)
run([PY, SC, "--work-dir", str(T / "w_resume"), "--num-workers", "0", "--stop-after-epochs", "2"] + common)
assert not (T / "w_resume" / "fractaldb1k_vmamba_encoder_epoch4.pth").exists()
r = run([PY, SC, "--work-dir", str(T / "w_resume"), "--num-workers", "0"] + common); assert "RESUMED" in r.stdout
s, rr = final(T / "w_straight"), final(T / "w_resume")
assert same(s, rr), "RESUME NOT EQUIVALENT"
h1 = json.load(open(T / "w_straight/pretraining_history.json")); h2 = json.load(open(T / "w_resume/pretraining_history.json"))
assert [x["loss"] for x in h1] == [x["loss"] for x in h2] and [x["learning_rate"] for x in h1] == [x["learning_rate"] for x in h2]
print("TEST 1a OK: 4 ep straight == 2 + 2 resumed (weights bitwise equal, loss & lr history equal)")
# 1b: three segments, different worker counts (augmentation independent of workers), 1 epoch each
run([PY, SC, "--work-dir", str(T / "w_3seg"), "--num-workers", "2", "--stop-after-epochs", "1"] + common)
run([PY, SC, "--work-dir", str(T / "w_3seg"), "--num-workers", "0", "--stop-after-epochs", "2"] + common)
run([PY, SC, "--work-dir", str(T / "w_3seg"), "--num-workers", "3"] + common)
assert same(s, final(T / "w_3seg")), "3-segment run with different worker counts differs"
print("TEST 1b OK: 1+2+1 epochs with workers 2/0/3 == straight run")
# 1c: corrupted latest_resume.pth -> falls back to .prev and still ends identical
run([PY, SC, "--work-dir", str(T / "w_corrupt"), "--num-workers", "0", "--stop-after-epochs", "3"] + common)
(T / "w_corrupt/latest_resume.pth").write_bytes(b"truncated")
r = run([PY, SC, "--work-dir", str(T / "w_corrupt"), "--num-workers", "0"] + common); assert "cannot read" in r.stdout and "RESUMED" in r.stdout
assert same(s, final(T / "w_corrupt"))
print("TEST 1c OK: corrupt latest -> resumed from .prev (epoch 2) -> identical final weights")
# 1d: time budget clean stop + resume
r = run([PY, SC, "--work-dir", str(T / "w_budget"), "--num-workers", "0", "--time-budget-sec", "0.001"] + common)
assert (T / "w_budget/INCOMPLETE_NEEDS_RESUME.txt").exists() and "TIME BUDGET" in r.stdout
for _ in range(5):
    run([PY, SC, "--work-dir", str(T / "w_budget"), "--num-workers", "0", "--time-budget-sec", "0.001"] + common)
    if (T / "w_budget/fractaldb1k_vmamba_encoder_epoch4.pth").exists(): break
assert same(s, final(T / "w_budget"))
r = run([PY, SC, "--work-dir", str(T / "w_budget"), "--num-workers", "0"] + common); assert "nothing to do" in r.stdout
print("TEST 1d OK: time-budget stop (INCOMPLETE marker) -> repeated resume -> identical; re-run after finish is a no-op")
# 3: safety: config mismatch / wrong counts must hard-fail
bad = subprocess.run([PY, SC, "--work-dir", str(T / "w_resume2"), "--num-workers", "0", "--stop-after-epochs", "1"] + common, capture_output=True, text=True)
assert bad.returncode == 0
mm = [x if x != "4" else "5" for x in common]
bad = subprocess.run([PY, SC, "--work-dir", str(T / "w_resume2"), "--num-workers", "0"] + mm, capture_output=True, text=True)
assert bad.returncode != 0 and "mismatch" in bad.stderr
bad = subprocess.run([PY, SC, "--work-dir", str(T / "w_cnt"), "--num-workers", "0"] + [x if x != "20" else "1000" for x in common], capture_output=True, text=True)
assert bad.returncode != 0 and "expected 1000" in bad.stderr
print("TEST 3 OK: epoch-count change on resume and wrong image counts raise errors")
print("ALL TESTS PASSED")
