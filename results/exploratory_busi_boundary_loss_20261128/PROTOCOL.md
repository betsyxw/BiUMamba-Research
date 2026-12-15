# BUSI boundary-loss extension: validation-only protocol (written 2026-11-28 JST, before any training)

Status: code prepared, CPU smoke-tested, launcher NOT submitted. Extension experiment only.
It is NOT part of the main table and does not replace any existing BUSI number.

## Fixed (unchanged from busi_v1_clean)
- Data/protocol files: research/protocols/busi_v1_clean (clean_manifest 33c4b57e..., splits train 371 / validation 53 / test 105,
  split_seed 42, validation_groups.txt c8e7a2e1..., frozen_augmentation.py b472929f...).
- Model code: models/vmunet/vmamba.py 309f4a7a... (same as the formal BUSI E1/E2_modify_2 runs), ImageNet VMamba-S init d73b47f4...
- Optimizer AdamW lr 1e-3 wd 1e-2, CosineAnnealingLR T_max 100 eta_min 1e-5, batch 32, 300 epochs, input 224 (resize + pad),
  augmentation hflip p0.5 + rotation +-15 deg p0.5, threshold 0.5, seeds 42 / 3407 / 2026.
- Checkpoint rule (unchanged): max validation lesion-positive mean Dice, then min validation HD95 (px).
- Trainer cannot build the test set (BUSIV1CleanDataset only allows train/validation).

## Changed (the only difference)
- Loss = (1 - alpha_e) * (BCE + soft Dice) + alpha_e * surface loss (Kervadec et al. 2019).
  Surface term = mean(prob * SDM); SDM = signed distance map of the GT mask computed AFTER augmentation, pixel units;
  normal images (empty GT) are skipped in the surface term.
- Primary schedule (paper "rebalance"): alpha_e = min(0.01 + 0.01 (e - 1), 0.99).

## Stages and decisions (validation only)
1. Screen: BiUMamba (E2_modify_2) + BL, seed 42, 1 run. Compare its best validation Dice / HD95 with the recorded
   seed-42 E2_modify_2 validation values (Dice 0.7604, HD95 36.23 px; RunPod RTX 4090; checkpoint 99b196a6...).
   Note: the new run is on A100; GPU differs from the reference run (disclose).
2. Go / no-go rule (declared now): continue only if seed-42 validation Dice is not lower than 0.7604 and validation HD95 is lower than 36.23 px.
   Otherwise stop and report; no tuning on test.
3. Optional alternative schedule, only if stage 1 fails and the user approves: alpha_max = 0.5 (one alternative, declared now).
   Any choice between schedules uses validation 3-seed mean Dice (then HD95) only.
4. Confirm: 3 seeds (42, 3407, 2026) for BiUMamba + BL AND VM-UNet (E1) + BL (same loss), so the E1 vs BiUMamba comparison stays fair.
5. Freeze: record loss config, schedule, checkpoints (sha256) before any test access.
6. Test once: run the frozen offline evaluator (research/protocols/busi_v1_clean/offline_evaluate_busi_v1_clean.py logic) on the
   105 test groups, once, for all frozen runs. Report all results, including no gain or a loss.

## Reporting
- Report as a separate extension table / Online Resource, clearly labelled. Validation numbers are optimistic for the selected setting.
- Main-table BUSI results (BCE + Dice) are unchanged. No SOTA claim.
- Validation set is small (46 lesion-positive groups: 30 benign, 16 malignant); seed-level validation differences are noisy.
