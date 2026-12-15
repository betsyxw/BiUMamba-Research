# Results whose training GPU is NOT an A100 (or is not recorded)

Added 2026-12-15. These files are kept apart from the A100 tables on purpose. Do not put these numbers in an A100 table.

## acdc25_test_eval_20261127_RTX4090_trained_checkpoints/
- ACDC 25% labels, seeds 3407 and 2026, Scratch / ImageNet / FractalDB-60, evaluated on the ACDC isolated test split (job 1107875).
- The six checkpoints were TRAINED on an NVIDIA GeForce RTX 4090 (the "cuda_device" field of every training_summary.json under checkpoints/ says so).
  The evaluation job itself ran on an A100-PCIE-40GB (ACDC25_SEEDS_MANIFEST.json). Checkpoint copies were verified by SHA256 (CHECKPOINT_COPY_VERIFY.txt).
- Results: results_job1107875/ACDC25_SEEDS_OVERALL.csv and ACDC25_SEEDS_PER_ORGAN.csv, plus per-volume CSV files.
  Test mean Dice by file: scratch 0.8737518529436054 (3407), 0.8816159171404733 (2026); imagenet 0.8945991980124316 (3407),
  0.8897156546068435 (2026); fractaldb60 0.8683676248184456 (3407), 0.8706927804608894 (2026).

## busi_postproc_val_20261128_exploratory_validation_only/
- Exploratory, validation only. CPU re-inference (job 1127225, partition VM-CPU) of BUSI v1_clean validation predictions from the existing
  BUSI formal E1 and E2_modify_2 checkpoints, with simple post-processing (small-object removal, active-contour variants).
- The training GPU of these checkpoints is not recorded in their training_summary.json. The seed-42 E2_modify_2 value (Dice 0.7604239748102029, HD95 36.227816752165054 px)
  is the value that the BUSI boundary-loss protocol calls "RunPod RTX 4090". So the checkpoints are most likely RTX 4090 runs. This is GPU-unverified.
- The CPU re-inference reproduces the recorded validation Dice and HD95 for all six checkpoints (sanity_check.json: pass = true, tolerance 0.001 Dice, 0.5 px HD95).
- Validation selection (val_selection_N.json, rule: max 3-seed mean val Dice, then min mean HD95, then smaller N):
  E1 -> rm_lt10, mean Dice 0.8129692479390439, mean HD95 28.038125007252905 px; E2_modify_2 -> rm_lt50, mean Dice 0.7859063122185989, mean HD95 30.098254638304805 px.
- No image, mask or prediction file is uploaded (val_predictions/ was left out). The BUSI test set was not used.

