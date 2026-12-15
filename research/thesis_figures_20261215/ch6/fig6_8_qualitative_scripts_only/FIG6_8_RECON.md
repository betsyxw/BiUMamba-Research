# Figure 6.8 (BUSI qualitative: ImageNet vs FractalDB-1k) - read-only recon, 2026-12-13 ~20:10 JST

Nothing was run or written on Hakusan. Only ls/cat/head/python-read of existing JSON. No BUSI test file content was opened
(test_groups.txt was only seen in a directory listing).

## What exists (Hakusan, ~ = /home/s2530007, root ~/BiUMamba)
- BUSI images + GT masks (all splits together): ~/BiUMamba/datasets/Dataset_BUSI_with_GT/{benign,malignant,normal} (1578 PNG)
- Frozen protocol: ~/BiUMamba/repos/BUSI_v1_clean_exec/research/protocols/busi_v1_clean/
  - splits/validation_groups.txt (53 groups = 46 lesion-positive [30 benign, 16 malignant] + 7 normal)
  - clean_manifest.csv (group_id, class_name, image_relpath, mask_relpaths, split, ...)
  - splits/train_groups.txt (371) ; splits/test_groups.txt (105) <- DO NOT READ
- Dataset class limited to train/validation: ~/BiUMamba/repos/BUSI_v1_clean_exec/experiments/BUSI_v1_clean/dataset_busi_v1_clean.py (BUSIV1CleanDataset)
- Frozen metric code: .../experiments/BUSI_v1_clean/validation_busi_v1_clean.py (_positive_metrics)
- Matched A100 ImageNet checkpoints (E2_modify_2 best_validation.pth, ~329 MB each):
  - seed 42   : ~/BiUMamba/busi_e2_a100_matched_20261129/runs/e2_modify_2_busi_v1_clean_full300_seed42_job1145350/training/checkpoints/best_validation.pth (best epoch 210)
  - seed 3407 : ~/BiUMamba/busi_e2_a100_matched_20261129/runs/e2_modify_2_busi_v1_clean_full300_seed3407_job1145351/training/checkpoints/best_validation.pth (best epoch 262)
  - seed 2026 : ...seed2026_job1145352/training/checkpoints/best_validation.pth (best epoch 40)
- FractalDB-1k A100 checkpoints (busi-fdb1k):
  - seed 42   : ~/BiUMamba/finetune_fdb1k_prep_20261207/runs/busi_fractaldb1k_B_sub300_seed42_job1228682/training/checkpoints/best_validation.pth (best epoch 163)
  - seed 3407 : ~/BiUMamba/finetune_fdb1k_prep_20261207/runs/busi_fractaldb1k_B_sub300_seed3407_job1228687/training/checkpoints/best_validation.pth (best epoch 213)
  - seed 2026 : job 1228692 still RUNNING (about epoch 49/300 at 20:10 JST; no best checkpoint to use yet)
  Each run dir also has final_epoch_300.pth (not to be used; selection rule is best validation).
- Aggregate-only history: <run>/training/validation_history.json (300 epochs of mean Dice/HD95/NSD + benign/malignant means).

## What does NOT exist
- No per-image validation predictions and no per-case Dice for the A100 ImageNet or FractalDB-1k runs: each run has only the two .pth files, training_summary.json and validation_history.json (aggregates).
- The only saved BUSI validation predictions are ~/BiUMamba/busi_postproc_val_20261128/results_job1127225/val_predictions/{E1,E2_modify_2}_seed{42,3407,2026}: RunPod RTX 4090 E1/E2 checkpoints, NOT the A100-matched ImageNet or FractalDB-1k models. Do not use them for Fig. 6.8.
- ~/BiUMamba/repos/BUSI_v1_clean_exec/experiments/BUSI_v1_clean/render_busi_qualitative.py (and its GitHub copy) is hard-wired to TEST groups (group_0013/0114/0301/0178) and private test outputs: do not reuse as is.

## Cleanest plan (needs the user's explicit OK: it writes a new directory and submits a job on Hakusan)
1. Copy (do not edit) ~/BiUMamba/busi_postproc_val_20261128/infer_val_postproc.py and run_val_postproc_cpu.slurm into a NEW dir, e.g. ~/BiUMamba/busi_qual_val_20261213/. That script is already validation-only, uses a CPU reference scan (CUDA_VISIBLE_DEVICES=""), has a sanity stage (recorded Dice within 1e-3, HD95 within 0.5 px) and saves per-image predictions.
2. Change only the RUNS list to ImageNet seeds 42/3407 and FDB-1k seeds 42/3407 (checkpoints above; E2_modify_2, grouped_2d_bidirectional_sum). Write a per-case CSV (group_id, class, Dice, HD95, NSD) and prediction masks for all 53 val groups per run. Sanity targets: ImageNet 73.93 / 76.14, FDB-1k 77.34 / 78.13 Val Dice; stop if outside tolerance.
3. Pre-declare the case-selection rule BEFORE looking at images, e.g. fixed seed 3407; per class (benign, malignant) pick the validation cases at the median and at the 10th/90th percentile of (Dice_FDB1k - Dice_ImageNet). Put the rule in the caption (no cherry-picking).
4. Copy predictions to the box and render locally: columns Image | GT | ImageNet | FractalDB-1k, GT contour green, prediction contour red, per-case Dice printed; restore predictions to original size with the same padding logic as render_busi_qualitative.py.
5. Add the seed-2026 pair after job 1228692 finishes (~20:55 JST) if all three seeds are wanted. Runtime on CPU is minutes (the old 6-checkpoint job took ~123 s per run).
