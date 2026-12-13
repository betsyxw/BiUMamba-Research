# FractalDB-1k pre-training and interim downstream results (Hakusan A100)

Recorded: 2026-12-13 15:43 JST (Asia/Tokyo).
This is an interim record. It was compiled from read-only checks on Hakusan. No existing file in this repository was changed.

## Scope and limits

- All new results below were run on Hakusan A100 GPUs. They are compared only with earlier results that were also run on A100. Results from the RTX 4090 (for example, the paper Table 6 numbers) are not placed in the same comparison table as A100 numbers.
- The model is BiUMamba (E2_modify_2). Downstream fine-tuning uses 300 epochs and three fixed seeds: 42, 3407 and 2026.
- Model selection uses the validation set only.
- Synapse FDB-1k results are validation only. BUSI FDB-1k results are validation only; the BUSI test set was not used (`test_dataset_constructed: false`).
- ACDC 25% has no A100 FractalDB-60 control. BUSI has no FractalDB-60 control.
- Not all three seeds are finished for every setting, so no 3-seed mean and standard deviation are reported for FDB-1k yet.
- No statistical test was run for these interim numbers. Small differences are not called significant or equivalent here.

## 1. FractalDB-1k pre-training (completed)

- Data: official FractalDB-1k subset `B_sub300` (1000 classes).
- Seed 42, 90 epochs, BiUMamba (E2_modify_2) VMamba encoder, Hakusan A100.
- Finished on 2026-12-10 13:20 JST (resume job 1225389, exit 0).
- Final epoch 90: train loss 0.0529, train accuracy 98.92%.
- Train accuracy during pre-training: epoch 51: 96.99%; epoch 72: 98.55%; epoch 84: 98.87%; epoch 88: 98.89%; epoch 89: 98.91%; epoch 90: 98.92%.
- Saved encoder checkpoint: `fractaldb1k_vmamba_encoder_epoch90.pth`, SHA256 `fbfb77ff54e0159c37b4cb33abdbe980f7e55f3c5e40e8c2e4ab119f41f262a0`.
- Guard audits matched 117 encoder tensors (13,752,480 parameters) and 91 mirrored decoder tensors (12,088,512 parameters).

## 2. Downstream fine-tuning status

15 jobs (1228678 to 1228692): 5 settings (Synapse CT, ACDC 100%, ACDC 50%, ACDC 25%, BUSI) x 3 seeds.

As of 2026-12-13 15:43 JST:

- 9 of 15 finished, all with exit 0.
- 2 running: `syn-fdb1k-3407` (job 1228683) and `syn-fdb1k-2026` (job 1228688).
- 4 pending: ACDC 100%, ACDC 50%, ACDC 25% and BUSI, all seed 2026.

## 3. Interim downstream results (FDB-1k, A100)

### ACDC 100%

| Run | Job | Best epoch | Val Dice | Val HD95 | Isolated test Dice | Isolated test HD95 | Isolated test NSD@1mm |
|---|---|---:|---:|---:|---:|---:|---:|
| FDB-1k seed 42 | 1228679 | 244 | 89.01% | 3.12 mm | 90.21% | 3.30 mm | 90.05% |
| FDB-1k seed 3407 | 1228684 | 225 | 88.98% | 2.99 mm | 89.80% | 4.17 mm | 89.58% |
| FDB-1k seed 2026 | - | pending | pending | pending | pending | pending | pending |

Same-hardware A100 baselines, validation Dice (seed 3407 / seed 2026):

| Pre-training | Seed 3407 | Seed 2026 |
|---|---:|---:|
| FractalDB-60 | 89.06% | 88.97% |
| ImageNet | 90.19% | 89.81% |
| Scratch | 89.25% | 89.38% |

### ACDC 50%

| Run | Job | Best epoch | Val Dice | Val HD95 | Isolated test Dice | Isolated test HD95 | Isolated test NSD@1mm |
|---|---|---:|---:|---:|---:|---:|---:|
| FDB-1k seed 42 | 1228680 | 225 | 87.71% | 3.37 mm | 88.34% | 4.71 mm | 87.10% |
| FDB-1k seed 3407 | 1228685 | 266 | 87.80% | 3.98 mm | 89.19% | 3.50 mm | 88.42% |
| FDB-1k seed 2026 | - | pending | pending | pending | pending | pending | pending |

Same-hardware A100 baselines, validation Dice (seed 3407 / seed 2026):

| Pre-training | Seed 3407 | Seed 2026 |
|---|---:|---:|
| FractalDB-60 | 87.52% | 87.77% |
| ImageNet | 89.29% | 89.11% |
| Scratch | 84.28% | 87.39% |

### ACDC 25% (no A100 FractalDB-60 control)

| Run | Job | Best epoch | Val Dice | Val HD95 | Isolated test Dice | Isolated test HD95 | Isolated test NSD@1mm |
|---|---|---:|---:|---:|---:|---:|---:|
| FDB-1k seed 42 | 1228681 | 250 | 86.45% | 3.93 mm | 87.61% | 5.44 mm | 85.63% |
| FDB-1k seed 3407 | 1228686 | 262 | 86.44% | 4.48 mm | 87.13% | 5.24 mm | 84.75% |
| FDB-1k seed 2026 | - | pending | pending | pending | pending | pending | pending |

Note: earlier ACDC 25% FractalDB-60, ImageNet and Scratch runs were done on an RTX 4090. They are not listed here and are not compared with these A100 numbers.

### Synapse CT (validation only)

| Run | Job | Best epoch | Val Dice | Val HD95 |
|---|---|---:|---:|---:|
| FDB-1k seed 42 | 1228678 | 202 | 76.53% | 8.75 voxels |
| FDB-1k seed 3407 | 1228683 | running | running | running |
| FDB-1k seed 2026 | 1228688 | running | running | running |

Same-hardware A100 baselines, validation Dice (seed 42 / seed 3407 / seed 2026):

| Pre-training | Seed 42 | Seed 3407 | Seed 2026 |
|---|---:|---:|---:|
| FractalDB-60 | 76.49% | 76.94% | 75.45% |
| ImageNet | 80.84% | 78.56% | 76.57% |
| Scratch | 79.60% | 70.79% | 74.17% |

FractalDB-60 seed 42 has a validation HD95 of 13.95 voxels, compared with 8.75 voxels for FDB-1k seed 42. This is one seed only.

### BUSI ultrasound (validation only, test set not used, no FractalDB-60 control)

| Run | Job | Best epoch | Val lesion-positive Dice | Val HD95 |
|---|---|---:|---:|---:|
| FDB-1k seed 42 | 1228682 | 163 | 77.34% | 34.96 px |
| FDB-1k seed 3407 | 1228687 | 213 | 78.13% | 23.25 px |
| FDB-1k seed 2026 | - | pending | pending | pending |

Same-hardware A100 ImageNet baseline (`busi_e2_a100_matched`), validation lesion-positive Dice:

| Seed | Val lesion-positive Dice | Val HD95 |
|---|---:|---:|
| 42 | 73.93% | 38.50 px |
| 3407 | 76.14% | 36.99 px |
| 2026 | 82.35% | 22.76 px |
| 3-seed mean +/- sd | 77.47 +/- 4.36% | - |

## 4. Interim takeaways

- On the same A100 hardware, scaling fractal pre-training from FractalDB-60 to FractalDB-1k gives similar validation Dice to FractalDB-60 on ACDC 100%, ACDC 50% and Synapse. FDB-1k remains below ImageNet on these settings.
- On BUSI, FDB-1k is higher than the matched A100 ImageNet baseline on both finished seeds (42 and 3407), and its validation HD95 is lower. Seed 2026 is still pending, and BUSI has a large difference between seeds (ImageNet seed 2026 is 82.35%). A conclusion needs the 3-seed results.
- The full 3-seed mean and standard deviation will be recorded after all 15 jobs finish.
