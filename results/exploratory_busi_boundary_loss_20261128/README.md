# BUSI boundary-loss extension (exploratory, validation only)

Added 2026-12-15. Not part of the main tables. See PROTOCOL.md (written 2026-11-28 before training).

- One run: BiUMamba (E2_modify_2) + Kervadec surface loss, BUSI v1_clean, seed 42, 300 epochs, job 1128383, Hakusan A100-PCIE-40GB,
  2026-11-29 00:18 to 01:27 JST, EXIT_CODE 0. Test set not built (test_dataset_constructed false).
- Best validation epoch 128; validation lesion-positive Dice 0.6190241461027919; validation HD95 52.46012342128524 px
  (runs/e2_modify_2_bl_busi_v1_clean_full300_seed42_job1128383/training/training_summary.json).
- The protocol compared this with the recorded seed-42 E2_modify_2 validation values (Dice 0.7604, HD95 36.23 px, RunPod RTX 4090; GPU differs).
  The declared go/no-go condition (Dice not lower and HD95 lower) is not met by these numbers.
- records/ keeps the CPU smoke-test records. The first smoke test hit its time limit and wrote no result (SMOKE_TEST_STATUS.txt).

