# FractalDB-1k pre-training and downstream results: final record (all 15 jobs finished)

Recorded: 2026-12-15 (Asia/Tokyo). This file is NEW. It does not change the interim record
(results/fdb1k_interim_20261213/FDB1K_INTERIM_RECORD_20261213.md), which stays as it was.
All values below are copied from files in this folder (per_run/, pretraining/, data/) or computed from them by
aggregate_fdb1k_final.py. Nothing was typed in by hand. The cross-check crosscheck_json_vs_per_run.py compared
39 Dice values in data/ch6_results.json with the training_summary.json files in this repository: 39 equal, 0 different
(tables/CROSSCHECK_JSON_VS_PER_RUN.txt).

## Scope and limits

- Model: BiUMamba (E2_modify_2, grouped_2d_bidirectional_sum). Downstream fine-tuning: 300 epochs, seeds 42, 3407, 2026.
- Every result here was run on Hakusan NVIDIA A100-PCIE-40GB (the gpu_info.txt file of each run says so). RTX 4090 /
  RunPod numbers are not mixed in. Same-A100 ACDC controls (Scratch, ImageNet, FractalDB-60) exist for seeds 3407 and 2026
  only, because their seed-42 runs were done on an RTX 4090. So those controls have n=2, and their SD is only a rough spread.
- Checkpoints are chosen with the validation set only. Synapse and BUSI numbers are validation only. The BUSI test set was
  never used (test_dataset_constructed is false in the BUSI summaries). ACDC "isolated test" is the ACDC isolated test split
  of the existing protocol.
- ACDC 25%: there is no same-A100 control, so only FractalDB-1k is listed. BUSI: there is no A100 Scratch or FractalDB-60 control.
- Mean and SD: sample SD (n-1). No significance test was run, so no difference below is called significant or equivalent.
- No checkpoint, image, mask or prediction file is stored in this repository.

## 1. FractalDB-1k pre-training (finished)

- Data: official FractalDB-1k, subset B_sub300 (300 images per class, 1000 classes, 300,000 images), selection SHA256
  40141644e39eee27c38a4d5e2bd6c31194229c9fedf8868083cb132552b59624.
- VMamba encoder of BiUMamba, seed 42, 90 epochs, batch 64, crop 224, Hakusan A100-PCIE-40GB.
- Two segments: job 1185067 (segment 0, node spcc-a100g07) and resume job 1225389 (segment 1, node spcc-a100g02).
  Finished 2026-12-10 (see pretraining/FINISHED_UTC_seg1.txt). Both exit codes are in pretraining/.
- Final epoch 90: train loss 0.052915256519195, train accuracy 0.9892133333333333 (98.92%).
- Encoder checkpoint fractaldb1k_vmamba_encoder_epoch90.pth (171,346,135 bytes) is NOT in this repository.
  SHA256 fbfb77ff54e0159c37b4cb33abdbe980f7e55f3c5e40e8c2e4ab119f41f262a0. The hash in
  pretraining/pretrain/pretraining_summary.json was checked again on Hakusan on 2026-12-15 with sha256sum (read only): same value.

## 2. Downstream fine-tuning: 15 jobs (1228678 to 1228692), all finished with exit code 0

Settings x seeds: Synapse CT, ACDC 100%, ACDC 50%, ACDC 25%, BUSI, each with seeds 42, 3407, 2026.
Started 2026-12-13 (JST) and the last job (1228688, Synapse seed 2026) finished 2026-12-13 22:08 JST.
Per-run files (run_manifest, gpu_info, EXIT_CODE, SHA256SUMS, guard output, training_summary, validation_history,
isolated-test CSV/JSON for ACDC) are under per_run/.
The FractalDB-1k encoder guard (guard_fdb1k_encoder.json in each run) is the same check as in the interim record.

## 3. Per-run results (copied from the run files; Dice and NSD are in percent)

### ACDC 100% labels (A100-PCIE-40GB)

| init | seed | job | best epoch | val Dice (%) | val HD95 (mm) | isolated-test Dice (%) | isolated-test HD95 (mm) | isolated-test NSD@1mm (%) |
|---|---|---|---|---|---|---|---|---|
| fractaldb1k | 42 | 1228679 | 244 | 89.0051 | 3.116 | 90.2135 | 3.297 | 90.0536 |
| fractaldb1k | 2026 | 1228689 | 268 | 89.2900 | 2.975 | 90.4916 | 2.853 | 90.6220 |
| fractaldb1k | 3407 | 1228684 | 225 | 88.9778 | 2.989 | 89.7985 | 4.166 | 89.5813 |
| fractaldb60 | 2026 | 1144978 | 275 | 88.9732 | 2.921 | 90.4780 | 2.796 | 90.4104 |
| fractaldb60 | 3407 | 1144975 | 276 | 89.0639 | 2.989 | 89.8086 | 3.392 | 89.1032 |
| imagenet | 2026 | 1144977 | 275 | 89.8148 | 2.757 | 90.6879 | 3.351 | 90.7838 |
| imagenet | 3407 | 1144974 | 126 | 90.1860 | 2.591 | 90.5784 | 2.950 | 90.6232 |
| scratch | 2026 | 1144976 | 279 | 89.3810 | 2.740 | 90.3403 | 3.549 | 90.6703 |
| scratch | 3407 | 1144973 | 256 | 89.2531 | 2.934 | 90.0151 | 3.560 | 90.0066 |

### ACDC 50% labels (A100-PCIE-40GB)

| init | seed | job | best epoch | val Dice (%) | val HD95 (mm) | isolated-test Dice (%) | isolated-test HD95 (mm) | isolated-test NSD@1mm (%) |
|---|---|---|---|---|---|---|---|---|
| fractaldb1k | 42 | 1228680 | 225 | 87.7136 | 3.374 | 88.3419 | 4.714 | 87.1010 |
| fractaldb1k | 2026 | 1228690 | 251 | 88.3644 | 3.707 | 89.1255 | 4.186 | 88.4276 |
| fractaldb1k | 3407 | 1228685 | 266 | 87.8009 | 3.983 | 89.1894 | 3.503 | 88.4186 |
| fractaldb60 | 2026 | 1108383 | 279 | 87.7748 | 3.675 | 88.5184 | 5.102 | 87.1661 |
| fractaldb60 | 3407 | 1108380 | 273 | 87.5192 | 3.691 | 88.7593 | 4.133 | 87.5664 |
| imagenet | 2026 | 1108382 | 241 | 89.1116 | 2.813 | 89.6246 | 3.736 | 89.0314 |
| imagenet | 3407 | 1108379 | 116 | 89.2895 | 2.760 | 90.0651 | 3.568 | 89.8293 |
| scratch | 2026 | 1108381 | 179 | 87.3936 | 5.515 | 88.0849 | 4.970 | 86.5555 |
| scratch | 3407 | 1108378 | 269 | 84.2849 | 4.821 | 85.3713 | 5.988 | 83.7980 |

### ACDC 25% labels (A100-PCIE-40GB)

| init | seed | job | best epoch | val Dice (%) | val HD95 (mm) | isolated-test Dice (%) | isolated-test HD95 (mm) | isolated-test NSD@1mm (%) |
|---|---|---|---|---|---|---|---|---|
| fractaldb1k | 42 | 1228681 | 250 | 86.4513 | 3.933 | 87.6113 | 5.444 | 85.6344 |
| fractaldb1k | 2026 | 1228691 | 270 | 86.7519 | 4.275 | 87.4807 | 5.072 | 85.4253 |
| fractaldb1k | 3407 | 1228686 | 262 | 86.4419 | 4.475 | 87.1277 | 5.245 | 84.7507 |

### BUSI (A100-PCIE-40GB, validation only; the BUSI test set was not used)

| init | seed | job | best epoch | val lesion-positive Dice (%) | val HD95 (px) | benign Dice (%) | malignant Dice (%) | n lesion-positive / n normal |
|---|---|---|---|---|---|---|---|---|
| fractaldb1k | 42 | 1228682 | 163 | 77.3416 | 34.957 | 78.5156 | 75.1403 | 46 / 7 |
| fractaldb1k | 2026 | 1228692 | 68 | 77.6696 | 34.036 | 77.5656 | 77.8645 | 46 / 7 |
| fractaldb1k | 3407 | 1228687 | 213 | 78.1333 | 23.253 | 80.4987 | 73.6983 | 46 / 7 |
| imagenet | 42 | 1145350 | 210 | 73.9257 | 38.498 | 73.2852 | 75.1267 | 46 / 7 |
| imagenet | 2026 | 1145352 | 40 | 82.3536 | 22.755 | 84.7412 | 77.8769 | 46 / 7 |
| imagenet | 3407 | 1145351 | 262 | 76.1355 | 36.992 | 77.7553 | 73.0986 | 46 / 7 |

### Synapse CT (A100-PCIE-40GB, validation only)

| init | seed | job | best epoch | val Dice (%) | val HD95 (voxel, protocol units) |
|---|---|---|---|---|---|
| fractaldb1k | 42 | 1228678 | 202 | 76.5299 | 8.748 |
| fractaldb1k | 2026 | 1228688 | 242 | 74.6053 | 10.890 |
| fractaldb1k | 3407 | 1228683 | 191 | 75.4555 | 11.494 |
| fractaldb60 | 42 | 903186 | 189 | 76.4921 | 13.946 |
| fractaldb60 | 2026 | 1107926 | 233 | 75.4476 | 17.364 |
| fractaldb60 | 3407 | 1107923 | 191 | 76.9437 | 12.079 |
| imagenet | 42 | 903185 | 270 | 80.8426 | 8.353 |
| imagenet | 2026 | 1107925 | 258 | 76.5700 | 11.345 |
| imagenet | 3407 | 1107922 | 211 | 78.5647 | 11.794 |
| scratch | 42 | 903184 | 262 | 79.6009 | 5.909 |
| scratch | 2026 | 1107924 | 257 | 74.1656 | 14.885 |
| scratch | 3407 | 1107921 | 273 | 70.7910 | 14.628 |


## 4. Mean ± sample SD

See tables/FDB1K_3SEED_STATS.md (display) and tables/FDB1K_3SEED_STATS.csv (full precision, with seeds and job IDs for every row).
Paired differences (FractalDB-1k minus a baseline, on seeds both have) are in tables/PAIRED_DELTAS_FDB1K_MINUS_BASELINE.csv.
Validation Dice summary (n is the number of seeds):

| Setting | FractalDB-1k | FractalDB-60 | ImageNet | Scratch |
|---|---|---|---|---|
| ACDC 100%, val Dice (%) | 89.09 ± 0.17 (n=3) | 89.02 ± 0.06 (n=2) | 90.00 ± 0.26 (n=2) | 89.32 ± 0.09 (n=2) |
| ACDC 50%, val Dice (%) | 87.96 ± 0.35 (n=3) | 87.65 ± 0.18 (n=2) | 89.20 ± 0.13 (n=2) | 85.84 ± 2.20 (n=2) |
| ACDC 25%, val Dice (%) | 86.55 ± 0.18 (n=3) | no A100 control | no A100 control | no A100 control |
| BUSI, val lesion-positive Dice (%) | 77.71 ± 0.40 (n=3) | no A100 control | 77.47 ± 4.37 (n=3) | no A100 control |
| Synapse, val Dice (%) | 75.53 ± 0.96 (n=3) | 76.29 ± 0.77 (n=3) | 78.66 ± 2.14 (n=3) | 74.85 ± 4.44 (n=3) |

ACDC isolated-test Dice (%), FractalDB-1k, n=3: 100% labels 90.17 ± 0.35; 50% labels 88.89 ± 0.47; 25% labels 87.41 ± 0.25.

Plain reading of these numbers (no test of significance was done): on ACDC 100%, FractalDB-1k and FractalDB-60 have almost the
same validation Dice and both are below ImageNet. On ACDC 50%, FractalDB-1k is above FractalDB-60 and Scratch and below
ImageNet. On BUSI, the FractalDB-1k mean is close to the ImageNet mean, and the ImageNet SD is much larger (seed 2026 of the
ImageNet run is 82.35%). On Synapse, FractalDB-1k is below ImageNet and FractalDB-60 and above Scratch. With 2 or 3 seeds and
different spreads, these gaps should not be over-read.

## 5. ACDC paired deltas (2026-12-14)

data/acdc_paired_deltas_20261214.json holds per-seed paired differences (FractalDB-1k minus matched A100 controls, seeds 3407 and 2026,
in percentage points and mm) and the matched-seed mean ± SD summary strings. It was computed
from the same training_summary.json and isolated_test/manifest.json files.

## 6. Files in this folder

- FDB1K_FINAL_RECORD_20261215.md (this file)
- aggregate_fdb1k_final.py, crosscheck_json_vs_per_run.py, harvest_hakusan_readonly.py (the read-only harvest that made the JSON)
- data/ch6_results.json, data/acdc_paired_deltas_20261214.json
- tables/FDB1K_3SEED_STATS.{csv,md}, tables/PAIRED_DELTAS_FDB1K_MINUS_BASELINE.csv, tables/CROSSCHECK_JSON_VS_PER_RUN.txt
- per_run/ (15 runs), pretraining/ (pre-training summary, history, logs, run manifest)
- Training and fine-tuning code: experiments/FractalDB1k/ ; same-A100 controls: results/a100_supplementary_20261127_20261201/

