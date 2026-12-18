# BiUMamba Research

**Last updated: 20261218**

## Latest updates

Newest first. New dates are written as YYYYMMDD. Older entries keep their original headings. The 20261015 and 20261007 notes and the earlier dated project history ([Update history](#update-history)) are further down.

### 20261218

This note records checked results and audits from 2026-12-16 and 2026-12-17. No new training was run for this note. The numbers are copied from those records. Each result names the GPU, the split, and the number of seeds.

**ACDC 100% and 50% A100 three-seed controls (jobs 1275903-1275908, completed 2026-12-16 JST).** The model is BiUMamba (E2_modify_2) on Hakusan NVIDIA A100-PCIE-40GB. The metrics below are isolated-test Dice, HD95 and NSD (20 patients, 40 ED/ES volumes). Jobs 1275903-1275908 are the seed-42 Scratch, ImageNet and FractalDB-60 runs at 100% and 50% labels. Seeds 3407 and 2026 for those three initializations were already finished on A100. FractalDB-1k was already three seeds on A100. RTX 4090 runs are kept in separate historical tables.

Per-seed isolated-test metrics (Hakusan A100):

(Bold = best among the 4 initializations within each Labels × Seed group: highest Dice/NSD, lowest HD95.)

| Labels | Seed | Initialization | Job | Test Dice (%) | Test HD95 (mm) | Test NSD@1mm (%) |
|---|---:|---|---:|---:|---:|---:|
| 100% | 42 | Scratch | 1275903 | 90.03 | 3.517 | 89.49 |
| 100% | 42 | ImageNet | 1275904 | **90.43** | 3.482 | **90.53** |
| 100% | 42 | FractalDB-60 | 1275905 | 90.17 | **3.184** | 90.13 |
| 100% | 42 | FractalDB-1k | 1228679 | 90.21 | 3.297 | 90.05 |
| 100% | 3407 | Scratch | 1144973 | 90.02 | 3.560 | 90.01 |
| 100% | 3407 | ImageNet | 1144974 | **90.58** | **2.950** | **90.62** |
| 100% | 3407 | FractalDB-60 | 1144975 | 89.81 | 3.392 | 89.10 |
| 100% | 3407 | FractalDB-1k | 1228684 | 89.80 | 4.166 | 89.58 |
| 100% | 2026 | Scratch | 1144976 | 90.34 | 3.549 | 90.67 |
| 100% | 2026 | ImageNet | 1144977 | **90.69** | 3.351 | **90.78** |
| 100% | 2026 | FractalDB-60 | 1144978 | 90.48 | **2.796** | 90.41 |
| 100% | 2026 | FractalDB-1k | 1228689 | 90.49 | 2.853 | 90.62 |
| 50% | 42 | Scratch | 1275906 | 88.27 | 4.892 | 86.73 |
| 50% | 42 | ImageNet | 1275907 | **90.15** | **3.254** | **89.83** |
| 50% | 42 | FractalDB-60 | 1275908 | 87.70 | 4.983 | 85.84 |
| 50% | 42 | FractalDB-1k | 1228680 | 88.34 | 4.714 | 87.10 |
| 50% | 3407 | Scratch | 1108378 | 85.37 | 5.988 | 83.80 |
| 50% | 3407 | ImageNet | 1108379 | **90.07** | 3.568 | **89.83** |
| 50% | 3407 | FractalDB-60 | 1108380 | 88.76 | 4.133 | 87.57 |
| 50% | 3407 | FractalDB-1k | 1228685 | 89.19 | **3.503** | 88.42 |
| 50% | 2026 | Scratch | 1108381 | 88.08 | 4.970 | 86.56 |
| 50% | 2026 | ImageNet | 1108382 | **89.62** | **3.736** | **89.03** |
| 50% | 2026 | FractalDB-60 | 1108383 | 88.52 | 5.102 | 87.17 |
| 50% | 2026 | FractalDB-1k | 1228690 | 89.13 | 4.186 | 88.43 |

Three-seed means on the same A100 isolated test (mean ± sample SD, n−1, n=3):

| Labels | Initialization | n | Test Dice (%) | Test HD95 (mm) | Test NSD@1mm (%) |
|---|---|---:|---:|---:|---:|
| 100% | Scratch | 3 | 90.13 ± 0.18 | 3.542 ± 0.022 | 90.06 ± 0.59 |
| 100% | ImageNet | 3 | **90.57 ± 0.13** | 3.261 ± 0.277 | **90.65 ± 0.13** |
| 100% | FractalDB-60 | 3 | 90.15 ± 0.33 | **3.124 ± 0.302** | 89.88 ± 0.69 |
| 100% | FractalDB-1k | 3 | 90.17 ± 0.35 | 3.439 ± 0.668 | 90.09 ± 0.52 |
| 50% | Scratch | 3 | 87.24 ± 1.62 | 5.283 ± 0.611 | 85.69 ± 1.64 |
| 50% | ImageNet | 3 | **89.95 ± 0.28** | **3.519 ± 0.245** | **89.56 ± 0.46** |
| 50% | FractalDB-60 | 3 | 88.33 ± 0.56 | 4.739 ± 0.528 | 86.86 ± 0.91 |
| 50% | FractalDB-1k | 3 | 88.89 ± 0.47 | 4.134 ± 0.607 | 87.98 ± 0.76 |

**Correction (ACDC 50%, Hakusan A100, isolated test).** An earlier comparison used the three-seed FractalDB-1k mean (88.89) against the two-seed Scratch mean (86.73; seeds 3407 and 2026 only). That unmatched gap was +2.16 pp (2.1575 pp). Seed 42 Scratch is now included (job 1275906, test Dice 88.27). The matched n=3 gap is **+1.64 pp** (88.89 − 87.24). The paired per-seed deltas (FractalDB-1k minus Scratch) are +0.07 (seed 42), +3.82 (seed 3407) and +1.04 (seed 2026). Their mean is +1.64 and their sample SD is 1.99. No significance test was run, so this difference is not reported as significant. On validation Dice the same n=3 comparison is 87.96 − 86.23 = +1.73 pp (the earlier unmatched figure was +2.12 pp).

**Hakusan job queue (squeue at 2026-12-17 19:52 JST).** 19 jobs were PENDING (Reason=Priority). Start-time estimates from that squeue are omitted here, because Slurm marks them as estimates that can change.

| Item | Jobs | Status |
|---|---|---|
| ACDC 100% and 50% seed-42 controls (Scratch, ImageNet, FractalDB-60) | 1275903-1275908 | COMPLETED 2026-12-16 (Hakusan A100) |
| ACDC 25% original nine control jobs | 1279705-1279713 | CANCELLED (recorded 2026-12-16); no results |
| ACDC 25% seed 42, resubmitted 2026-12-16 (Scratch, ImageNet, FractalDB-60) | 1291375, 1291377, 1291378 | PENDING |
| ACDC 25% seeds 3407 and 2026 (Scratch, ImageNet, FractalDB-60) | 6 jobs | Unsubmitted |
| Synapse A100 reruns, training only (E1 seed 42; BiUMamba seeds 42, 3407, 2026) | 1289569-1289572 | PENDING. A later formal test needs separate approval |
| ACDC A100 reruns (E1 and BiUMamba, seeds 42, 3407, 2026) | 1289666, 1289713-1289717 | PENDING |
| BUSI A100 reruns (E1 and BiUMamba, seeds 42, 3407, 2026) | 1289718-1289721, 1291373-1291374 | PENDING. Under the current freeze these runs are validation only |
| CPU numerical-equivalence test (E2_modify_1) | 1291305 | COMPLETED 2026-12-17 07:02 JST; output unread, so the match is not yet confirmed |

**BUSI normal-image false positives (validation only).** The validation split has 46 lesion images and 7 normal images. The model is BiUMamba on Hakusan A100. Each cell is the predicted positive-pixel fraction on that normal image (false-positive area). Seeds 42 and 3407 are from CPU re-inference job 1272996. The BUSI test set was not used.

| group_id | sample_id | ImageNet seed 42 | ImageNet seed 3407 | FractalDB-1k seed 42 | FractalDB-1k seed 3407 |
|---|---|---:|---:|---:|---:|
| group_0515 | normal (21) | 0.000% | 0.008% | 0.016% | 2.071% |
| group_0519 | normal (25) | 0.432% | 0.680% | 0.500% | 0.423% |
| group_0520 | normal (26) | 0.000% | 0.000% | 0.000% | 0.000% |
| group_0552 | normal (82) | 1.142% | 1.461% | 0.193% | 2.176% |
| group_0565 | normal (95) | 0.000% | 2.870% | 1.240% | 6.162% |
| group_0566 | normal (96) | 0.000% | 0.000% | 0.853% | 0.000% |
| group_0585 | normal (117) | 10.477% | 4.835% | 5.429% | 11.557% |

Normal images with false-positive area equal to 0, out of 7: ImageNet seed 42 = 4/7, ImageNet seed 3407 = 2/7, FractalDB-1k seed 42 = 1/7, FractalDB-1k seed 3407 = 2/7. Seed 2026 per-case validation rows for these normal images are missing from this record.

On 2026-12-15 an exploratory BUSI shape-complexity analysis (validation only, Hakusan A100, 46 lesion images; Simple n=23, Complex n=23) gave a null result. In the Complex group, ImageNet Dice was 75.25% and FractalDB-1k Dice was 73.66% (ΔDice −1.58 pp, 95% CI −4.97 to +1.54, Wilcoxon p = 0.94). The per-seed interactions were −5.69, +0.92 and −6.16, so the direction was not the same on every seed.

**P0 parameter-count audit (Synapse, 9-class head, 2026-12-17).** E1, BiUMamba, E6 and E5 share one SS2D class. That class registers the full four-direction tensors, and the forward pass reads a channel slice. Registered totals below are logged counts. Forward-active totals are computed from the slicing. The trainable count equals the registered count.

| Model | Registered | Trainable | Direction params unused in forward | Forward-active | Share of direction params used |
|---|---:|---:|---:|---:|---:|
| E1 | 27,427,761 | 27,427,761 | 0 | 27,427,761 | 100% |
| BiUMamba | 27,427,761 | 27,427,761 | 2,694,912 | 24,732,849 | 50% |
| E6 | 27,427,761 | 27,427,761 | 2,694,912 | 24,732,849 | 50% |
| E5 | 27,427,761 | 27,427,761 | 4,042,368 | 23,385,393 | 25% |

ACDC (4 classes) registers 27,427,636 parameters, and BUSI (1 class) registers 27,427,561. The difference is only the class head. Slices that the forward pass does not read are expected to have `.grad == 0` after backward. That expectation comes from static code reading. It was not checked at runtime. AdamW still applies weight decay to those slices, because the optimizer holds every registered parameter.

**Stage 1 to Stage 2 weight transfer.** FractalDB-60 and FractalDB-1k encoders were pre-trained with the standard four-direction SS2D (`scan_fusion="original"`). The loader copies each matched encoder tensor whole, under the same name, after an equal-shape check, and without slicing. Channel grouping happens only in the BiUMamba forward pass. Loaded weights stay trainable.

| Group | Treatment | Tensors | Parameters |
|---|---|---:|---:|
| Encoder (`patch_embed` and `layers.0` to `layers.3`) | Copied in full | 117 | 13,752,480 |
| Decoder blocks | Mirrored from the encoder | 91 | 12,088,512 |
| Upsample modules, `final_up`, `final_conv` | Random initialization | 14 | 1,586,644 |
| Extra ImageNet tensors (25 blocks in stage 3, plus classification norm and head) | Dropped | 329 | — |

FractalDB-60 and FractalDB-1k drop 0 tensors at load time, because those checkpoints are saved without the classification norm and head. The 117 and 91 counts match the initialization audits (encoder stage tensor counts 29/29/29/26).

**P1: T_max=100 and the 50-epoch screening.** `T_max=100` is inherited from the official VM-UNet Synapse config (`JCruan519/VM-UNet`, `configs/config_setting_synapse.py` line 125; `eta_min=1e-5`; 300 epochs). The official non-Synapse default (`configs/config_setting.py` line 138) is `T_max=50`. The scheduler steps once per epoch, so 300 epochs cover 1.5 cosine cycles (the learning rate is back at 1e-3 at epoch 201). Synapse, ACDC and BUSI fine-tuning use `T_max=100`. FractalDB-60 and FractalDB-1k pre-training use `T_max` equal to the epoch count (90).

The 2026-08-27 RunPod screening (50 epochs, seed 42) reported Dice 72.54% for E2_modify_1 and 75.07% for E2_modify_2 on the 12 official Synapse `test_vol_h5` cases (HD95 35.58 and 40.42). The Chapter 6 master lists that hardware as RunPod RTX 4090. The screening logs themselves do not store a GPU name. There was no validation split yet (the synapse_v2 14/4 split was frozen on 2026-08-30). The checkpoint was the one with the lowest training loss. These test-set scores were used to take E2_modify_2 forward to the 300-epoch run. The thesis should disclose this. ACDC and BUSI were not part of that screening.

**Profiling latency (A100 job 1107489, completed).** On Hakusan A100, with random initialization, batch 1 and input 1×3×224×224, BiUMamba calls one fused `selective_scan` per SS2D block (15 blocks, 15 scan kernels), as E1 does. In the profiler that scan is shorter for BiUMamba (1.5268 ms) than for E1 (2.1387 ms), because each direction scans half the channels. The whole forward is slower: CUDA-event means are 22.525 ± 0.358 ms for BiUMamba and 11.513 ± 0.246 ms for E1 (fp32). The extra time comes from small surrounding ops. Profiler durations include profiler overhead, so the counts below are the stable part of that record.

| Per forward (fp32 profiler, job 1107489) | E1 | BiUMamba |
|---|---:|---:|
| Kernels | 478 | 660 |
| `aten::bmm` | 30 | 120 |
| `aten::cat` | 33 | 123 |
| `aten::flip` | not in the top list | 60 |
| `selective_scan` kernels | 15 (2.1387 ms) | 15 (1.5268 ms) |

**Other reporting points.**

- The published Synapse E1 formal-test mean, 76.84 ± 1.15, mixes two GPUs. Seed 42 is 76.24 on RunPod RTX 4090. Seed 3407 is 76.12 on Hakusan A100. Seed 2026 is 78.17 on Hakusan A100. It should not be cited as a single-hardware average.
- On the same A100 job 1107489, AMP (FP16 autocast) inference is slower than FP32 and uses more peak allocated memory. CUDA-event means: E1 16.516 ms (AMP) and 11.513 ms (FP32); BiUMamba 28.435 ms (AMP) and 22.525 ms (FP32). Peak allocated memory: E1 0.2203 GB (AMP) and 0.1711 GB (FP32); BiUMamba 0.1973 GB (AMP) and 0.1578 GB (FP32). The run uses random initialization, batch 1, and inference only.
- For the MBEC BUSI 105-case test set, Hakusan already holds A100 `best_validation.pth` checkpoints for BiUMamba ImageNet (jobs 1145350-1145352) and FractalDB-1k (jobs 1228682, 1228687, 1228692). No test inference has been run on them. The BUSI test set stays frozen.

**Status lines this entry replaces.** This entry updates the status. The files named below are unchanged.

- The 20261214 and 20261215 notes below say that 15 ACDC A100 control jobs (1275903-1275908 and 1279705-1279713) are still pending. Jobs 1275903-1275908 completed on 2026-12-16. Jobs 1279705-1279713 were cancelled (recorded 2026-12-16) and have no results.
- `results/a100_supplementary_20261127_20261201/profiling_job1107489/README.md` has the heading "NOT RUN, NOT SUBMITTED". Job 1107489 has finished. Its outputs are in that directory, under `results_20261128T174328Z_job1107489/`.
- `research/thesis_figures_20261215/ch6/README.md` refers to captions that are "still running". The Chapter 6 FractalDB-1k tables are complete for three seeds, and the ACDC 100% and 50% controls in this entry are three-seed A100 results.

### 20261215

We uploaded the results, scripts and thesis figures that were on Hakusan or on the working box but not yet in this repository. No new training was done today. The new folders are:

- `results/fdb1k_final_20261213/`: final record of FractalDB-1k pre-training and all 15 downstream jobs, with 3-seed mean ± sample SD tables, per-run files, and the ACDC paired-delta file.
- `results/a100_supplementary_20261127_20261201/`: A100 control runs (ACDC label fractions, Synapse transfer seeds, BUSI matched runs) and an A100 profiling run.
- `results/gpu_unverified_or_rtx4090_trained_checkpoints_20261127_20261128/`: results whose checkpoints were trained on an RTX 4090 or whose training GPU is not recorded. They are kept apart on purpose.
- `results/exploratory_busi_boundary_loss_20261128/`: one exploratory BUSI validation run.
- `experiments/FractalDB1k/`: pre-training, fine-tuning and encoder-guard scripts and slurm files.
- `research/investigations_20261202_20261207/`: investigation notes. `research/thesis_figures_20261215/`: thesis figure files, scripts and source records.

Key result: with all three seeds, FractalDB-1k gives validation Dice of 89.09 ± 0.17 (ACDC 100%), 87.96 ± 0.35 (ACDC 50%), 86.55 ± 0.18 (ACDC 25%), 77.71 ± 0.40 (BUSI) and 75.53 ± 0.96 (Synapse). See the 20261213 entry for the controls. The A100 tables contain Hakusan A100 runs only; results from RTX 4090-trained checkpoints are in a separate, labeled folder and are not mixed in. We did not upload any checkpoint, BUSI image, mask or prediction, and we did not use the BUSI test set. The 15 new ACDC A100 control jobs (1275903-1275908 and 1279705-1279713) are still pending, so there are no results for them yet.

- Thesis Figures 1.1 to 1.3 were added under `research/thesis_figures_20261215/` (folders `fig1_1_modalities_v2`, `fig1_2_challenges_v2`, `fig1_3_ss2d`). Each folder has the generating script and the source record. Figures 1.1 and 1.2 (and Figure 1.3 v2) show real Synapse, ACDC or BUSI images, so their finished PDF and PNG files are not uploaded. Figure 1.3 v1, a vector schematic without any medical image, is uploaded as PDF and PNG.

- We made two small fixes in this README. The old "Update history" section no longer says that new entries go there; it now points to Latest updates. The link to the patient-level forest plot now points to the PDF file, because the PNG file does not exist.

- We also updated the "Last updated" date at the top of this README to 20261215.

### 20261214

We made the Chapter 1, 2 and 6 figures for the thesis (Figure 1.4 v5, Figure 2.3 v1, and the Chapter 6 figures). We also computed ACDC paired differences between FractalDB-1k and the same-A100 controls on seeds 3407 and 2026 (`results/fdb1k_final_20261213/data/acdc_paired_deltas_20261214.json`). On the ACDC isolated test split, the matched-seed Dice (%) values (mean ± SD) in that file are:

- 100% labels: Scratch 90.18 ± 0.23, ImageNet 90.63 ± 0.08, FractalDB-60 90.14 ± 0.47, FractalDB-1k 90.15 ± 0.49.
- 50% labels: Scratch 86.73 ± 1.92, ImageNet 89.84 ± 0.31, FractalDB-60 88.64 ± 0.17, FractalDB-1k 89.16 ± 0.05.
- 25% labels: FractalDB-1k 87.30 ± 0.25 (no same-A100 control).

With two seeds the SD is only a rough spread, and no significance test was run. The 15 ACDC A100 control jobs were submitted on this day and are pending.

### 20261213

All 15 FractalDB-1k downstream jobs (1228678 to 1228692) finished with exit code 0 on Hakusan A100-PCIE-40GB; the last one (job 1228688, Synapse seed 2026) ended at 22:08 JST. The final record is `results/fdb1k_final_20261213/FDB1K_FINAL_RECORD_20261215.md`. The interim record from earlier today is unchanged. Validation results, mean ± sample SD over 3 seeds (42, 3407, 2026) for FractalDB-1k:

- ACDC 100% labels: val Dice 89.09 ± 0.17, isolated-test Dice 90.17 ± 0.35.
- ACDC 50% labels: val Dice 87.96 ± 0.35, isolated-test Dice 88.89 ± 0.47.
- ACDC 25% labels: val Dice 86.55 ± 0.18, isolated-test Dice 87.41 ± 0.25.
- BUSI (validation only): lesion-positive Dice 77.71 ± 0.40.
- Synapse CT (validation only): Dice 75.53 ± 0.96.

Same-A100 controls (validation Dice; the ACDC controls have 2 seeds): ACDC 100%: Scratch 89.32, ImageNet 90.00, FractalDB-60 89.02. ACDC 50%: Scratch 85.84, ImageNet 89.20, FractalDB-60 87.65. BUSI ImageNet 77.47 ± 4.37 (3 seeds). Synapse (3 seeds): Scratch 74.85 ± 4.44, ImageNet 78.66 ± 2.14, FractalDB-60 76.29 ± 0.77. No significance test was run. The pre-training encoder checkpoint (SHA256 fbfb77ff54e0159c37b4cb33abdbe980f7e55f3c5e40e8c2e4ab119f41f262a0) is not uploaded.

### 2026-12-13: FractalDB-1k pre-training and interim downstream results

We added a new file, `results/fdb1k_interim_20261213/FDB1K_INTERIM_RECORD_20261213.md`. It records the finished FractalDB-1k pre-training on Hakusan A100 and the interim downstream results of the FractalDB-1k fine-tuning jobs.

The FractalDB-1k pre-training (official FractalDB-1k subset B_sub300, 1000 classes, seed 42, 90 epochs) finished on 2026-12-10. The final train loss was 0.0529 and the final train accuracy was 98.92%.

As of 2026-12-13 15:43 JST, 9 of the 15 fine-tuning jobs had finished, 2 were running, and 4 were pending. The new file lists the finished results for ACDC 100%, ACDC 50%, ACDC 25%, Synapse CT and BUSI, with the job IDs.

All new results were run on A100 GPUs. They are compared only with earlier A100 results. RTX 4090 results are not mixed with A100 results in the same table. The Synapse and BUSI FractalDB-1k results are validation only, and the BUSI test set was not used. ACDC 25% and BUSI have no A100 FractalDB-60 control.

On the same A100 hardware, FractalDB-1k gives similar validation Dice to FractalDB-60 on ACDC 100%, ACDC 50% and Synapse, and remains below ImageNet. On BUSI, FractalDB-1k is higher than the matched A100 ImageNet baseline on the two finished seeds, but seed 2026 is still pending. These are interim results. The 3-seed mean and standard deviation will be added after all 15 jobs finish.

The repository `.gitignore` contains `results/**`. The new file was added with `git add -f`. The `.gitignore` file was not changed.

- We also updated the "Last updated" date at the top of this README to 20261213.

### 20261207

We prepared the FractalDB-1k fine-tuning code: the ACDC, Synapse and BUSI training scripts, the encoder guard script (guard_fdb1k_encoder.py), the evaluation script and the slurm files, each with a diff against the FractalDB-60 version. The preparation record is `research/investigations_20261202_20261207/finetune_fdb1k_prep_20261207/RECORD_20261207.md`. The code is in `experiments/FractalDB1k/`.

### 20261202

We investigated why the 100-class pre-training job 1145824 (our own ultrasound-like fractal data, not the official FractalDB) did not learn. The read-only report says its output was constant from epoch 1 to 2 and the gradient was almost zero, while a small CNN on the same images reached 54.6% validation accuracy on 100 classes after 15 epochs (chance is 1%). We also compared the FractalDB-60, FDB-100 and FractalDB-1k configurations. Both reports (written in Chinese) are in `research/investigations_20261202_20261207/`.

### 20261201

The three BUSI A100 runs of BiUMamba (E2_modify_2, ImageNet initialization; jobs 1145350, 1145351, 1145352) finished on 2026-12-01. Validation lesion-positive Dice is 73.93, 76.14 and 82.35 for seeds 42, 3407 and 2026; the mean is 77.47 ± 4.37 and the validation HD95 is 32.75 ± 8.69 px. These are validation numbers only (BUSI test set not used). The last ACDC label-fraction control run (seeds 3407 and 2026, jobs 1108378-1108383 and 1144973-1144978) also finished on 2026-12-01 (03:04 JST). Files: `results/a100_supplementary_20261127_20261201/`.

### 2026-12-01: Table 7 Synapse correction and unit labels

The Synapse rows in `research/paper_evidence_20260912/paper_tables/csv/Table7_paired_statistical_tests.csv` were outdated. They used an earlier aggregation that dropped six valid empty-gallbladder penalty rows.

We did not rewrite that old file in place. We added a SUPERSEDED notice next to it. We also added a corrected CSV. The corrected Synapse numbers come from `research/hakusan/STEP20_CORRECTION_REPORT_20260909.md`. The ACDC and BUSI rows are the same as before.

We also added a unit note. Some Synapse table headers still said "HD95 (mm)" or "NSD@1mm". The evaluation uses spacing (1,1,1), so these values are protocol units, not verified CT millimetres. We corrected those headers in the listed report and table files. We did not change the numeric values in those files. We did not edit `reproducibility/SOURCE_RECOVERY_AUDIT.md`.

- We also updated the "Last updated" date at the top of this README to 20261201.

### 20261130

The Synapse transfer runs for seeds 3407 and 2026 (jobs 1107921 to 1107926; Scratch, ImageNet, FractalDB-60) finished on Hakusan A100 by 2026-11-30 18:17 JST. With the seed-42 runs (jobs 903184-903186), the 3-seed validation Dice is 74.85 ± 4.44 (Scratch), 78.66 ± 2.14 (ImageNet) and 76.29 ± 0.77 (FractalDB-60). The official FractalDB-1k archive was downloaded on 2026-11-29 (SHA256 1afb2d72187f2fb6fb03fedb782d8b0227e9e050a893c02febc362393754205b); on 2026-11-30 the CPU extraction and 256 px conversion were submitted (records in `experiments/FractalDB1k/records/`).

### 20261129

A100 profiling job 1107489 ran at 02:43 JST (batch 32): training peak_alloc_GB is 12.7913 for VM-UNet (E1) and 9.649 for BiUMamba (E2_modify_2). One exploratory BUSI boundary-loss run (job 1128383, seed 42, A100, validation only) gave lesion-positive Dice 0.6190241461027919 and HD95 52.46012342128524 px, which does not meet the go/no-go condition written in its protocol. The ACDC 25% test evaluation (job 1107875) of six checkpoints that were trained on an RTX 4090 was also done; it is stored in a separate folder and is not an A100 result.

### 20261128

We ran a CPU-only post-processing study on BUSI validation predictions of the existing E1 and E2_modify_2 checkpoints (job 1127225; validation only; exploratory). The selected variants were rm_lt10 for E1 (mean Dice 0.8129692479390439, mean HD95 28.038125007252905 px) and rm_lt50 for E2_modify_2 (mean Dice 0.7859063122185989, mean HD95 30.098254638304805 px). The training GPU of these checkpoints is not recorded, so the files are in the GPU-unverified folder.

### 2026-11-28: Synapse v2 validation results table

We added three files under `results/val_table_20261128/`: `RESULTS_TABLE_VAL.md`, `RESULTS_TABLE_VAL.csv`, and `SOURCES.txt`.

The table reports validation results only. It uses the Synapse v2 protocol, with 4 validation cases. The three seeds (42, 3407, and 2026) were fixed in advance. This table does not include test-set results.

The G4-Single row is incomplete (2 of 3 seeds finished). The G4-Paired row is incomplete (0 of 3 seeds finished).

On the validation set, E1 (VM-UNet) has the best Dice (0.7995 ± 0.0078) and the best HD95. BiUMamba has a lower validation Dice (0.7878 ± 0.0145). BiUMamba uses half the scan budget (2HWC vs 4HWC). On the same RTX 4090, it also uses less training memory (9.71 GB vs 12.85 GB). With only 4 validation cases, these differences may be within noise.

The repository `.gitignore` contains `results/**`. The three files were added with `git add -f`. The `.gitignore` file was not changed.

- We also updated the "Last updated" date at the top of this README to 20261128.

### 20261015

**20261015 — Six-model source-completeness repair.** Explicit E1, E2,
E2_modify_1, E2_modify_2, E3 and E4-v1 source/config selection is now available
in the [reproduction guide](reproducibility/README.md). Missing E3 and E4-v1
implementation snapshots were restored from an archived execution-code copy.
BiUMamba requires `grouped_2d_bidirectional_sum`; `bidirectional_sum` is E2.
This update repairs public source coverage and adds maintained training and
evaluation entry points; it does not claim recovery of every original training
commit or numerical retraining. See the [source audit](reproducibility/SOURCE_RECOVERY_AUDIT.md).

### 20261007

**20261007 — Memory and model-file sizes are now reported in decimal GB
(`1 GB = 1,000,000,000 bytes`).** Published reports, tables, workbooks and
memory plots have been numerically converted. Device logs and original
benchmark records retain their native units for reproducibility. This is a
unit presentation update; accuracy, timings and percentage reductions are
unchanged. See the [conversion audit](research/unit_standardization_20261007/README.md).

**Research Author and Repository Maintainer:** xuwen

**Affiliation:** Japan Advanced Institute of Science and Technology (JAIST)

**GitHub:** [@betsyxw](https://github.com/betsyxw)

Research-specific designs, experiment implementations, ablation records,
evaluation reports, and reproducibility documentation in this repository are
maintained by **xuwen**. The original VM-UNet/VMamba code remains attributed to
its upstream authors under the retained license. See [`AUTHORS.md`](AUTHORS.md).

## Project overview

Research repository for the master's project:

> **BiUMamba: Memory-Efficient Channel-Grouped Bidirectional Scanning
> for Medical Image Segmentation**

BiUMamba (E2_modify_2) assigns horizontal and vertical bidirectional scans to
separate channel groups and uses fixed-sum fusion. Adaptive fusion variants
are exploratory ablations. FractalDB-60 is a separate study of
natural-image-free initialization.

## Current progress

**20260912 — The paper evidence package has been regenerated and frozen.**

Formal E1/BiUMamba three-seed results are available for Synapse, ACDC and BUSI.
The Synapse empty-mask aggregation audit is complete, and downstream
Tables 1–7 and statistical figures have been regenerated locally. All 289
mapped numerical cells passed the earlier source/value check; the expanded
final audit covers 774 mapped table cells with zero failures. This update supersedes
the previous approximate 90% progress statement; it is not a live job-status
report for Hakusan.

The preselected Synapse E1-Narrow memory-control experiment is also complete
for seeds `42`, `2026` and `3407`. It provides a direct test of channel-grouped
scanning against the simpler alternative of narrowing the original E1 model.

The final GitHub-safe evidence package now includes the related-work comparison,
method differentiation table, `4HWC -> 2HWC` derivation, research-question-based
scan ablation, the E1-Narrow matched-memory control, Pareto figures, the
cross-dataset scope table, patient-level paired statistics, a forest plot,
manuscript-ready Discussion and Limitations, and a cell-level source map.
All 774 mapped cells passed the final cross-check. Medical-image qualitative
panels and the complete freeze archive remain outside GitHub.

See the [updated conclusions and reports](research/hakusan/),
[Step 20 correction](research/hakusan/STEP20_CORRECTION_REPORT_20260909.md)
and [final paper evidence package](research/paper_evidence_20260912/).

### Update history

- **20261015** — Added explicit source/config directories for all six E1--E4
  variants, recovered E3 static fusion and E4-v1 adaptive-gate code, local model
  wrappers, a guarded model registry, common Synapse-v2 training/evaluation
  commands, source hashes and release checks. Original formal-training commits
  remain subject to the documented provenance gaps; scientific results and E5
  status are unchanged. CUDA numerical reproduction was not performed here.

- **20260906** — Updated overall progress to approximately 90%, noted remaining
  work on Hakusan, made this README English-only, and clarified the final
  fixed-sum BiUMamba design and the separate exploratory pre-training study.

- **20260909** — Replaced the outdated progress estimate with verified candidate-release status; added corrected Synapse paired statistics and report links; clarified the training-memory advantage, inference-latency cost, BUSI limitation and lack of equivalence evidence.

- **20260911** — Added the formal three-seed E1-Narrow Synapse control, patient-level paired statistics, the strict RTX 4090 inference benchmark, and updated Tables 2, 4 and 6. The new control supports BiUMamba over simple narrowing for the observed accuracy-memory balance, while preserving the existing claim limits.

- **20260912** — Froze the GitHub-safe final paper evidence: expanded related work, method-difference table, E1/BiUMamba diagram, analytical scan-core derivation, research-question-based Table 2, E1-Narrow matched-memory comparison, Dice/NSD-memory Pareto figures, cross-dataset Table 4, patient-level Table 7 and forest plot, rewritten Discussion and Limitations, claim audit, cell-level source map and regenerated workbook. The central claim is a dataset-dependent training-memory trade-off, not higher accuracy or universal speed.

- **20260912** — Added direct repository access to the final public-safe
  [method diagram](research/result_img/paper_evidence_20260912/Figure_method_E1_vs_BiUMamba.png),
  [Dice–memory Pareto figure](research/result_img/paper_evidence_20260912/Figure_pareto_Dice_vs_memory.png),
  [NSD–memory Pareto figure](research/result_img/paper_evidence_20260912/Figure_pareto_NSD_vs_memory.png),
  and [patient-level forest plot](research/result_img/paper_evidence_20260912/Figure_patient_level_forest_plot.pdf).
  The corresponding PDF files remain in the same directory.

- **20261201** — Marked the Synapse rows of the public Table 7 CSV as superseded. Added a corrected Table 7 file. The corrected Synapse statistics come from the 20260909 Step 20 correction report. The ACDC and BUSI rows are unchanged. Added a unit note. Corrected Synapse table headers that wrongly said "HD95 (mm)" or "NSD@1mm". Those Synapse values are protocol units. No experimental numbers in the header-only files were changed. `reproducibility/SOURCE_RECOVERY_AUDIT.md` was not edited.

New updates are now recorded at the top of this README, in [Latest updates](#latest-updates).

### Experimental status

- E1: original four-direction VM-UNet baseline — completed.
- E2: forward/reverse row-major scan with fixed sum — completed; below E1.
- E2_modify_1: alternating-axis bidirectional scan — 50-epoch screening completed. The report, metrics, manifest, logs, and matched comparison are mirrored in [`research/runs/E2_modify_1_screen50/`](research/runs/E2_modify_1_screen50/).
- E2_modify_2: channel-grouped 2D bidirectional scan — formal three-seed evaluation is complete on Synapse, ACDC and BUSI. It is now treated as an efficiency-oriented method, not a universal accuracy improvement.
- E1-Narrow: original four-direction E1 with SS2D expansion reduced to `1.50` — the preselected near-memory-matched Synapse control completed 300 epochs and isolated testing for all three fixed seeds. No post-hoc seed was added.
- E3: static learnable fusion on E2_modify_2 — 50-epoch screening and the full 300-epoch run completed; the final result did not outperform E2_modify_2.
- E4: constrained sample/channel adaptive gate on the same coverage-preserving structure — 50-epoch screening and 300-epoch full run completed; the full run was a Red result and exposed a screen/full reproducibility mismatch.
- E4 Version 2-B: separately named stabilized-gate ablation — deterministic A/A checks and a formal 50-epoch screening run completed. Training stability improved, but accuracy did not justify a 300-epoch extension.
- Datasets: formal three-seed tests are complete on Synapse CT, ACDC cardiac MRI and BUSI breast ultrasound. The FractalDB-60 low-label study is complete and did not show a stable advantage in the ACDC setting.

### Formal three-seed cross-dataset results (reviewed 20260909)

All formal comparisons use the fixed seeds `42`, `3407` and `2026`, matched
E1/E2_modify_2 training settings, validation-selected checkpoints and isolated
test sets.

| Dataset | Image type | E1 Dice | E2_modify_2 Dice | Dice change | Main efficiency evidence | Decision |
|---|---|---:|---:|---:|---|---|
| Synapse | Abdominal CT | 76.84 ± 1.15% | 76.66 ± 1.22% | -0.18 pp | Training peak memory -24.41%; unified inference latency +42.12% | Yellow |
| ACDC | Cardiac MRI | 90.77 ± 0.24% | 90.73 ± 0.15% | -0.046 pp | Training peak memory -24.93%; unified inference latency +78.79% | Yellow |
| BUSI | Breast ultrasound | 75.46 ± 0.87% | 72.60 ± 2.50% | -2.86 pp | Training peak memory -24.93%; unified inference latency +39.28% | Negative accuracy result |

The grouped two-axis scan consistently reduced peak training memory by about
24-25%, but its accuracy was dataset-dependent. It kept mean Dice close to E1
on Synapse and ACDC, while it did not preserve E1 accuracy on BUSI. The current
defensible conclusion is therefore an **accuracy-memory trade-off**, not
universal superiority. These findings concern this implementation and protocol,
not all Mamba architectures.

In the completed same-RTX-4090 inference benchmark, E2_modify_2 reduced peak
inference memory but increased mean latency by 42.12% on Synapse, 78.79% on
ACDC, and 39.28% on BUSI. Thus, the approximately 50% lower analytical SS2D
scan-core workload does not translate into a runtime speedup in the current
implementation. Whole-model FLOPs are explicitly reported as estimates.

- [`research/runs/synapse_v2_formal_3seed_comparison/`](research/runs/synapse_v2_formal_3seed_comparison/)
- [`research/runs/acdc_v1_formal_three_seed_runpod/`](research/runs/acdc_v1_formal_three_seed_runpod/)
- [`research/runs/busi_v1_clean_formal_three_seed/`](research/runs/busi_v1_clean_formal_three_seed/)
- [`research/runs/step19_unified_efficiency_20260906/`](research/runs/step19_unified_efficiency_20260906/)

### Corrected paired statistics and main conclusion (20260909)

The previous Step 20 aggregation incorrectly dropped six single-empty
case-organ-seed rows. The correction retains their stored penalties and
excludes only both-empty undefined pairs (none occurred in these six runs).
It does not change checkpoints or rerun raw-mask evaluation. The Synapse
descriptive Dice values in the table above were already correct.

After averaging the three seeds within each patient, the corrected Synapse
analysis uses 12 independent cases and 10,000 bootstrap resamples
(seed 20260909).

| Metric | BiUMamba minus E1 | Unadjusted bootstrap 95% CI | Raw p | Holm p |
|---|---:|---|---:|---:|
| Dice (percentage points) | -0.18072 | [-1.00645, +0.70612] | 0.697696 | 1.000000 |
| HD95 (protocol units) | +0.99505 | [-0.74899, +2.70181] | 0.300065 | 0.900196 |
| NSD (percentage points) | -0.00069 | [-0.75680, +0.83275] | 0.998731 | 1.000000 |

Holm adjustment covers the three overall metrics. Synapse distances use the
stored unit-spacing protocol, not verified physical CT millimetres. ACDC/BUSI
statistics are unchanged in this update.

**Main contribution:** a channel-grouped bidirectional scan that preserves
horizontal and vertical coverage while reducing peak training memory by
approximately 24–25%. Synapse and ACDC show small observed mean accuracy
differences and no statistically significant patient-level differences.
BUSI shows significantly worse Dice and NSD and higher HD95.

**Limitations:** no equivalence or non-inferiority test was performed, so
"equivalent", "no accuracy loss" and universal accuracy improvement are not
supported. The current strict RTX 4090 benchmark shows increased inference
latency on all three datasets, despite lower analytical scan-core workload.
The contribution is an observed accuracy–memory trade-off with runtime
costs and dataset-dependent limitations, not a speedup claim.

### Near-memory-matched E1-Narrow control (20260911)

To test whether BiUMamba's result could be reproduced by simply shrinking the
baseline, four E1 width candidates received short memory-only calibration.
The SS2D expansion `1.50` candidate was selected before full training and was
then evaluated with the fixed seeds `42`, `2026` and `3407`. Every run completed
300 epochs and used the same frozen Synapse split and 12-case isolated test set.

| Method | Dice (%) | HD95 | NSD (%) | Peak training allocated | Parameters | Strict inference latency |
|---|---:|---:|---:|---:|---:|---:|
| E1 / VM-UNet | 76.84 ± 1.15 | 32.13 ± 4.95 | 71.59 ± 2.25 | 12.842 GB | 27.43 M | 4.955 ± 0.544 ms |
| E1-Narrow | 75.04 ± 2.82 | 33.89 ± 3.99 | 69.15 ± 2.34 | 10.168 GB | 21.36 M | 10.740 ± 0.187 ms |
| BiUMamba | 76.66 ± 1.22 | 33.12 ± 5.06 | 71.59 ± 1.73 | 9.707 GB | 27.43 M | 7.043 ± 0.832 ms |

Each patient was first averaged across the three seeds before paired testing.
Relative to E1, E1-Narrow had significantly lower Dice and NSD after Holm
correction. Relative to E1-Narrow, BiUMamba's observed Dice was `1.62`
percentage points higher, but this difference did not remain significant after
Holm correction (`p=0.0683`). Its NSD was `2.44` percentage points higher and
remained significant (`p=0.0111`); HD95 did not differ significantly.

BiUMamba also had lower observed seed-level variability for Dice (`1.22` versus
`2.82` percentage points) and NSD (`1.73` versus `2.34` percentage points).
With only three fixed seeds, this is descriptive stability evidence rather than
a formal variance test.

The control therefore supports retaining BiUMamba for the observed
accuracy-memory balance. Simple narrowing reduced parameters but also reduced
Dice and NSD. BiUMamba used slightly less peak allocated training memory than
E1-Narrow and had lower strict inference latency while retaining the original
model capacity. Original E1 remained the fastest, so these findings do not
support a universal speedup claim.

The GitHub-safe statistics, strict benchmark record, updated tables and paper
conclusion are archived in
[`research/runs/e1_narrow_synapse_3seed_20260911/`](research/runs/e1_narrow_synapse_3seed_20260911/).

### Natural-image-free pre-training (20260909)

Under the frozen ACDC 25% label protocol, FractalDB-60 did not outperform
training from scratch and remained below ImageNet initialization across the
three fixed seeds. The 50% and 100% runs use seed 42 only and are exploratory;
they cannot overturn the formal 25% conclusion or support a general
low-label advantage. This negative finding is specific to our setting.

### Historical training story and screening evidence

E2 reduced the original four SS2D directions to row-major forward/reverse scans.
It reduced mean epoch time and peak memory, but Dice decreased from `80.05%` to
`78.61%` and HD95 worsened from `24.61` to `26.11`. This negative control
suggested that bidirectionality alone was insufficient because the transposed
vertical scan pair had been removed.

Two coverage-recovery variants were therefore implemented and tested under a
matched 50-epoch Synapse screening protocol (seed 42, batch size 32, 224x224
input, and the same initialization and optimization settings):

| Variant | Design | Mean Dice | Mean HD95 | Final loss | Mean epoch time | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| E2_modify_1 | Alternating horizontal/vertical bidirectional blocks | 72.54% | **35.58** | 0.1478 | 213.81 s | **10.901 GB** |
| E2_modify_2 | Channel-grouped horizontal/vertical bidirectional scan in every block | **75.07%** | 40.42 | **0.1307** | **170.71 s** | 11.551 GB |

E2_modify_2 was selected for the first full 300-epoch validation because it
improved Dice by `2.53` percentage points, improved Dice in seven of eight
organs, reduced final loss, and trained about `20.16%` faster per epoch than
E2_modify_1. Its HD95 was `4.84` worse, so this is a provisional selection—not
evidence that the method is already superior. This screening result motivated
the later 300-epoch and formal three-seed evaluations reported above. E1/E2
(300 epochs) and E2_modify_1/E2_modify_2 (50 epochs) are not treated as directly
comparable final results.

### Historical single-seed 300-epoch comparison

This historical comparison uses the archived checkpoint selected by each training
run. It is separate from the formal isolated-test comparison above. For E2_modify_2, the training script selected Epoch 297 by minimum training
loss; the resulting checkpoint achieved `80.2540%` Mean Dice and `21.9206`
Mean HD95.

| Experiment | Scan and fusion design | Checkpoint epoch | Mean Dice ↑ | Mean HD95 ↓ | Training time | Mean epoch time | Peak GPU memory |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | Original VM-UNet four-direction SS2D + fixed sum | 286 | 80.0488% | 24.6136 | 14 h 49 m | 177.86 s | 15.377 GB |
| E2 | Row-major forward/backward + fixed sum | 299 | 78.6080% | 26.1111 | 13 h 42 m | 164.48 s | **11.269 GB** |
| **E2_modify_2** | **Channel-grouped horizontal/vertical bidirectional scan + fixed sum** | **297** | **80.2540%** | **21.9206** | **13 h 05 m** | **157.06 s** | 11.551 GB |
| E3 | Channel-grouped horizontal/vertical bidirectional scan + static learnable fusion | 286 | 80.0049% | 25.5669 | 11 h 35 m | **139.09 s** | 13.587 GB |
| E4 Version 1 | Channel-grouped horizontal/vertical bidirectional scan + constrained adaptive gate | 285 | 70.9089% | 35.3190 | 9 h 49 m | **117.91 s** | 14.191 GB |

Compared with E1, E2_modify_2 improved Dice by `0.2052` percentage points,
reduced HD95 by `2.6931` (`10.94%`), reduced training time by `11.69%`, and
reduced peak GPU memory by `24.88%`. Compared with E2, it recovered `1.6460`
Dice points and reduced HD95 by `4.1906`. This is consistent with directional
coverage being important, but does not establish it as the sole cause of the
performance difference. The grouped-2D design retains both scan axes with a
lower directional scan workload than the original implementation. These values are retained as historical
single-seed evidence; the formal three-seed results above supersede them for
the final cross-dataset conclusion.

The complete archive report, overall and per-organ CSV comparisons, and
structured manifest are available in
[`research/runs/e2_modify_2_synapse_seed42/`](research/runs/e2_modify_2_synapse_seed42/).

E3 reached `80.0049%` Mean Dice and `25.5669` Mean HD95 after 300 epochs.
Compared with E2_modify_2, Dice decreased by `0.2491` percentage points and
HD95 worsened by `3.6464`. Dice improved only for pancreas and stomach, while
six of eight organs decreased; right-kidney HD95 deteriorated from `31.5460`
to `56.1532`. The learned static weights remained close to equal fusion. E3 is
therefore retained as a negative/neutral ablation: preserving two-dimensional
coverage is the main structural gain, whereas input-independent static fusion
is insufficient. E2_modify_2 remains the current reference model.

The E3 full-run archive, five-experiment overall comparison, per-organ CSV,
manifest, and Chinese/English/Japanese presentation summary are available in
[`research/runs/E3_fusion_300_epochs/`](research/runs/E3_fusion_300_epochs/).

E4 Version 1 reached `70.9089%` Mean Dice and `35.3190` Mean HD95. Compared
with E2_modify_2, Dice decreased by `9.3451` percentage points and HD95
worsened by `13.3985`; all eight organs lost Dice. Although the mean epoch
time was `24.93%` shorter, peak memory increased by `22.86%`. Moreover, the
full run's Epoch-50 loss (`0.7409`) diverged sharply from the favorable
screening run (`0.1146`) despite matching logged settings. E4 is therefore a
negative ablation, and its initialization/determinism mismatch must be audited
before another full run. E2_modify_2 remains the current reference model.

The E4 archive, six-experiment overall comparison, eight-organ comparison and
manifest are available in
[`research/runs/E4_version_1_full300/`](research/runs/E4_version_1_full300/).

The subsequent deterministic A/A audit froze the E4 source and ran two matched
12-epoch trajectories. Both runs began from the same model hash and used the
same batch order at every epoch, yet their model and checkpoint hashes differed
from Epoch 1; the maximum loss difference was `0.042850100568` at Epoch 11.
The gate also reached the `tanh` limits of `-1` and `+1` during Epoch 1. This is
a Red result for bitwise reproducibility, not proof that adaptive fusion is
theoretically invalid. Formal E4 comparisons therefore require multiple seeds,
while gate stabilization must be tested as a separately named ablation. The
scripts, aggregate evidence, and decision record are archived in
[`research/runs/E4_determinism_AA/`](research/runs/E4_determinism_AA/).

E4 Version 2-B was then created as a separate stabilization ablation rather
than replacing Version 1. It uses a `0.1x` gate learning rate, five frozen gate
epochs, an alpha ramp from `0` to `0.25`, gradient clipping, equal-fusion
regularization, context normalization, and temperature scaling. Alpha was also
made persistent in checkpoints and verified by save/reload testing. The formal
50-epoch run completed normally with `74.9931%` Mean Dice, `37.9087` Mean
HD95, `97.81 s` mean epoch time, and `12.058 GB` peak allocated memory.

This is a positive engineering-stability result but a negative/inconclusive
accuracy ablation. E4 Version 2-B reserved 433 of the 2,211 training slices for
held-out checkpoint selection, unlike the earlier experiments that trained on
all 2,211 slices. It therefore must not be ranked as a controlled architecture
comparison. A direct 300-epoch extension is not justified, and E2_modify_2
remains the current main model. The source snapshot, seven-experiment table,
eight-organ table, workbook, manifest, and negative-ablation analysis are in
[`research/runs/E4_v2_stabilized_b_epoch50/`](research/runs/E4_v2_stabilized_b_epoch50/).

### E3 50-epoch screening result

E3 replaces fixed-sum fusion on the E2_modify_2 grouped-2D structure with
static learnable fusion. Under the matched 50-epoch protocol, E3 achieved
`75.6773%` Mean Dice and `36.0624` Mean HD95, compared with `75.0737%` and
`40.4159` for E2_modify_2. Dice therefore improved by `0.6035` percentage
points and HD95 decreased by `4.3535`. Mean epoch time decreased from
`170.71 s` to `152.66 s`, while sampled peak memory increased from `11,016`
to `13.587 GB`.

This is a short single-seed screening result, not a direct comparison with the
300-epoch E1/E2/E2_modify_2 results. It motivated the completed E3 300-epoch
run described above. Right-kidney Dice and the spleen HD95 outlier remain
explicit risks. The report and structured comparisons are archived in
[`research/runs/E3_fusion_50_epochs/`](research/runs/E3_fusion_50_epochs/).

Datasets, pretrained weights, checkpoints, NIfTI outputs and credentials are
intentionally excluded. See [`research/`](research/) for the experiment design,
environment lock and verified results.

## Upstream attribution

This work is derived from the official VM-UNet implementation. The upstream
README and Apache-2.0 license are retained below.

---

# VM-UNet
This is the official code repository for "VM-UNet: Vision Mamba UNet for Medical
Image Segmentation". {[Arxiv Paper](https://arxiv.org/abs/2402.02491)}

## Abstract
In the realm of medical image segmentation, both CNN-based and Transformer-based models have been extensively explored. However, CNNs exhibit limitations in long-range modeling capabilities, whereas Transformers are hampered by their quadratic computational complexity. Recently, State Space Models (SSMs), exemplified by Mamba, have emerged as a promising approach. They not only excel in modeling long-range interactions but also maintain a linear computational complexity. In this paper, leveraging state space models, we propose a U-shape architecture model for medical image segmentation, named Vision Mamba UNet (VM-UNet). Specifically, the Visual State Space (VSS) block is introduced as the foundation block to capture extensive contextual information, and an asymmetrical encoder-decoder structure is constructed. We conduct comprehensive experiments on the ISIC17, ISIC18, and Synapse datasets, and the results indicate that VM-UNet performs competitively in medical image segmentation tasks. To our best knowledge, this is the first medical image segmentation model constructed based on the pure SSM-based model. We aim to establish a baseline and provide valuable insights for the future development of more efficient and effective SSM-based segmentation systems.

## 0. Main Environments
```bash
conda create -n vmunet python=3.8
conda activate vmunet
pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install packaging
pip install timm==0.4.12
pip install pytest chardet yacs termcolor
pip install submitit tensorboardX
pip install triton==2.0.0
pip install causal_conv1d==1.0.0  # causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
pip install mamba_ssm==1.0.1  # mmamba_ssm-1.0.1+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
pip install scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy yacs
```
The .whl files of causal_conv1d and mamba_ssm could be found here. {[Baidu](https://pan.baidu.com/s/1Tibn8Xh4FMwj0ths8Ufazw?pwd=uu5k) or [GoogleDrive](https://drive.google.com/drive/folders/1ZJjc7sdyd-6KfI7c8R6rDN8bcTz3QkCx?usp=sharing)}

## 1. Prepare the dataset

### ISIC datasets
- The ISIC17 and ISIC18 datasets, divided into a 7:3 ratio, can be found here {[Baidu](https://pan.baidu.com/s/1Y0YupaH21yDN5uldl7IcZA?pwd=dybm)}.

- After downloading the datasets, you are supposed to put them into './data/isic17/' and './data/isic18/', and the file format reference is as follows. (take the ISIC17 dataset as an example.)

- './data/isic17/'
  - train
    - images
      - .png
    - masks
      - .png
  - val
    - images
      - .png
    - masks
      - .png

### Synapse datasets

- For the Synapse dataset, you could follow [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) to download the dataset, or you could download them from {[Baidu](https://pan.baidu.com/s/1JCXBfRL9y1cjfJUKtbEhiQ?pwd=9jti)}.

- After downloading the datasets, you are supposed to put them into './data/Synapse/', and the file format reference is as follows.

- './data/Synapse/'
  - lists
    - list_Synapse
      - all.lst
      - test_vol.txt
      - train.txt
  - test_vol_h5
    - casexxxx.npy.h5
  - train_npz
    - casexxxx_slicexxx.npz

## 2. Prepare the pre_trained weights

- The weights of the pre-trained VMamba could be downloaded from [Baidu](https://pan.baidu.com/s/1ci_YvPPEiUT2bIIK5x8Igw?pwd=wnyy) or [GoogleDrive](https://drive.google.com/drive/folders/1ZJjc7sdyd-6KfI7c8R6rDN8bcTz3QkCx?usp=sharing). After that, the pre-trained weights should be stored in './pretrained_weights/'.



## 3. Train the VM-UNet
```bash
cd VM-UNet
python train.py  # Train and test VM-UNet on the ISIC17 or ISIC18 dataset.
python train_synapse.py  # Train and test VM-UNet on the Synapse dataset.
```

**NOTE**: If you want to use the trained checkpoint for inference testing only and save the corresponding test images, you can follow these steps:

- **In `config_setting`**:
   - Set the parameter `only_test_and_save_figs` to `True`.
   - Fill in the path of the trained checkpoint in `best_ckpt_path`.
   - Specify the save path for test images in `img_save_path`.

- **Execute the script**:
   After setting the above parameters, you can run `train.py`.

## 4. Obtain the outputs
- After trianing, you could obtain the results in './results/'

## 5. Trained VM-UNet Checkpoint

- You can also obtain our trained VM-UNet on ISIC17, ISIC18 and Synapse from [Baidu Netdisk](https://pan.baidu.com/s/1lygUOFo6fMF_wS_dskwpBQ?pwd=5z00) or [GoogleDrive](https://drive.google.com/drive/folders/1ZJjc7sdyd-6KfI7c8R6rDN8bcTz3QkCx?usp=sharing).

## 6. Acknowledgments

- We thank the authors of [VMamba](https://github.com/MzeroMiko/VMamba) and [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) for their open-source codes.

## Update log

The update log is now at the top of this README, in [Latest updates](#latest-updates).
