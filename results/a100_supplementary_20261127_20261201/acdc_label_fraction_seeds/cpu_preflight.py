#!/usr/bin/env python3
"""CPU-only preflight (no training): init loading audit, split checks, argparse. Run with cwd = ACDC repo."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

NEW = Path("/home/s2530007/BiUMamba/acdc_label_fraction_seeds_20261127")
ROOT = Path("/home/s2530007/BiUMamba")
CKPT = {
    "imagenet": ROOT / "repos/E2_modify_2_synapse_v2_exec/pre_trained_weights/vmamba_small_e238_ema.pth",
    "fractaldb60": ROOT / "checkpoints/fractaldb60_vmamba_encoder_epoch90.pth",
}
EXPECTED_CKPT_SHA = {
    "imagenet": "d73b47f4e1ef6d21b103a6555d04363ba0939b775770ae659956cd4d2503ad39",
    "fractaldb60": "ba5d60a0b4f260b28f3acc5726c31706b2ce4c67f7adcfc48a209fc807a07c37",
}
# seed-42 RunPod initialization_audit.json values (step16 archive)
EXPECTED_AUDIT = {"matched_encoder_tensors": 117, "matched_encoder_parameters": 13752480,
                  "mirrored_decoder_tensors": 91, "mirrored_decoder_parameters": 12088512,
                  "matched_encoder_stage_tensors": {"0": 29, "1": 29, "2": 29, "3": 26}}
EXPECTED_SPLIT_SHA = {
    "test_patients.txt": "043388a6f69f436e6a8084073b6a5216975912c2c3fc0a667bab2d195e4d1825",
    "train_patients_50pct.txt": "88bccd11e978827b8440f8445cfe35dac121fe801bb57208469121eed1027700",
    "train_patients_100pct.txt": "d2bec93123b85ca4f7a7da3a86848a41b86f7f5a6717bc70828f6d5fb984f618",
}
EXPECTED_SRC_SOURCE_COUNT = {"imagenet": 446, "fractaldb60": 117}

repo = Path.cwd().resolve()
sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location("trainer_copy", NEW / "train_acdc25.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
from models.vmunet.vmunet import VMUNet  # noqa: E402

ok = True
out = {}
prot = repo / "research/protocols/acdc_fractaldb60_pilot_v1"
for name, exp in EXPECTED_SPLIT_SHA.items():
    got = tr.sha256(prot / "splits" / name)
    out[f"sha_{name}"] = got
    ok &= got == exp
    print(f"split {name}: {got} {'MATCH' if got == exp else 'MISMATCH'}")
read = lambda n: [l.strip() for l in (prot / "splits" / n).read_text().splitlines() if l.strip()]
test, val, t50, t100 = (set(read(n)) for n in ["test_patients.txt", "validation_patients.txt",
                                                 "train_patients_50pct.txt", "train_patients_100pct.txt"])
iso = not (test & (val | t100 | t50)) and not (val & t100)
nested = t50 <= t100
print(f"counts test={len(test)} val={len(val)} t50={len(t50)} t100={len(t100)}; test isolated={iso}; 50 subset of 100={nested}")
ok &= iso and nested and (len(test), len(val), len(t50), len(t100)) == (20, 10, 35, 70)
for cond, path in CKPT.items():
    s = tr.sha256(path)
    model = VMUNet(num_classes=4, input_channels=3, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
                   drop_path_rate=0.2, load_ckpt_path=None, scan_fusion="grouped_2d_bidirectional_sum")
    rep = tr.load_audited_initialization(model, cond, path)
    good = s == EXPECTED_CKPT_SHA[cond] and all(json.loads(json.dumps(rep[k])) == v for k, v in EXPECTED_AUDIT.items()) \
        and rep["source_tensor_count"] == EXPECTED_SRC_SOURCE_COUNT[cond]
    ok &= good
    out[cond] = {"sha256": s, **{k: rep[k] for k in list(EXPECTED_AUDIT) + ["source_tensor_count"]}}
    print(cond, json.dumps(out[cond], sort_keys=True), "PASS" if good else "FAIL")
model = VMUNet(num_classes=4, input_channels=3, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
               drop_path_rate=0.2, load_ckpt_path=None, scan_fusion="grouped_2d_bidirectional_sum")
rep = tr.load_audited_initialization(model, "scratch", None)
print("scratch", rep["matched_encoder_tensors"], rep["mirrored_decoder_tensors"])
ok &= rep["matched_encoder_tensors"] == 0
for frac in (50, 100):
    from research.protocols.acdc_fractaldb60_pilot_v1.dataset_acdc25 import ACDCLabelFractionSlices
    ds = ACDCLabelFractionSlices(ROOT / "datasets/ACDC_hf_preprocessed_train100", prot, "train", label_fraction=frac)
    print(f"train{frac}: patients={len(ds.patients)} slices={len(ds)}")
    out[f"train{frac}_slices"] = len(ds)
    ok &= len(ds.patients) == {50: 35, 100: 70}[frac]
h = subprocess.run([sys.executable, str(NEW / "train_acdc25.py"), "--help"], capture_output=True, text=True)
print("argparse --help rc", h.returncode, "seed choices ok", "3407" in h.stdout and "2026" in h.stdout)
ok &= h.returncode == 0 and "3407" in h.stdout
out["overall_pass"] = bool(ok)
(NEW / "CPU_PREFLIGHT_RESULT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("OVERALL", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
