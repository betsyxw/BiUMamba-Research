# Hakusan A100 supplementary results (2026-10-26 to 2026-12-01)

Added 2026-12-15. All runs here have gpu_info.txt = NVIDIA A100-PCIE-40GB and EXIT_CODE 0. Only small result files are kept
(summaries, validation history, CSV/JSON, scripts, slurm). No checkpoint, image, mask or prediction is stored.

| Folder | What it is | Runs / jobs | Split |
|---|---|---|---|
| acdc_label_fraction_seeds/ | ACDC 100% and 50% labels, seeds 3407 and 2026, Scratch / ImageNet / FractalDB-60 | 12 runs, jobs 1108378-1108383 (50%) and 1144973-1144978 (100%); finished 2026-11-29 to 2026-12-01 JST | val + ACDC isolated test |
| synapse_transfer_seeds/ | Synapse CT transfer, Scratch / ImageNet / FractalDB-60, seeds 42, 3407, 2026 | 9 runs, jobs 903184-903186 (seed 42), 1107921-1107923 (3407), 1107924-1107926 (2026); finished 2026-10-27 to 2026-11-30 JST | validation only |
| busi_e2_a100_matched/ | BUSI v1_clean, BiUMamba (E2_modify_2) with ImageNet VMamba-S initialization, seeds 42, 3407, 2026 | jobs 1145350-1145352; 2026-12-01 JST | validation only (BUSI test set not built) |
| profiling_job1107489/ | Latency and training-memory profile on one A100 | job 1107489, 2026-11-29 02:43 JST (node spcc-a100g01) | no dataset metric |

The mean ± sample SD tables that use these runs are in
../fdb1k_final_20261213/tables/FDB1K_3SEED_STATS.md (ACDC controls have n=2 because seed 42 of the ACDC controls was run on an RTX 4090;
that run is not here and is not mixed in).

## BUSI A100 matched runs (validation, lesion-positive mean Dice; from busi_e2_a100_matched_val_mean_sd.csv)

Seed 42 (job 1145350): 0.7392573062528456. Seed 3407 (job 1145351): 0.7613554049538556. Seed 2026 (job 1145352): 0.8235361174039342.
Mean 0.7747162762035451, sample SD 0.043699132287418466 (n-1). HD95 and the other columns are in the CSV files.
These are validation numbers and are not a replacement for the BUSI formal test results in the paper tables.

## Profiling (job 1107489, A100-PCIE-40GB, batch 32 for the training-memory table)

Training peak_alloc_GB (column of train_memory.csv): VM-UNet(E1) 12.7913; BiUMamba(E2_modify_2) 9.649; G4-Single 8.0911;
G4-Paired 10.1713; VM-UNet-Narrow(E1-Narrow, expand=1.5) 10.1067.
Inference latency, fp32, event mean in ms (latency_memory_profile_summary.csv): E1 11.512934408187867; BiUMamba 22.52523675918579;
G4-Single 24.084952421188355; G4-Paired 35.73934953689575; E1-Narrow 14.056902260780335.
The full table, the raw results.json and the run metadata (torch 1.13.0+cu117) are in profiling_job1107489/. The big trace files were not uploaded.

