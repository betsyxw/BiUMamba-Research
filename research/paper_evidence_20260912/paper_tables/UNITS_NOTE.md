# UNITS_NOTE: Synapse HD95 and NSD are protocol units

Date: 2026-12-01 (JST, Asia/Tokyo)

## Correction

On the frozen Synapse v2 protocol, evaluation uses spacing (1, 1, 1). HD95 is therefore in protocol-space units, not verified original CT millimetres. The NSD tolerance is one protocol unit, not a verified 1 mm physical tolerance.

This is already stated in `research/hakusan/STEP20_CORRECTION_REPORT_20260909.md`:

> Synapse evaluation uses spacing (1,1,1). HD95 is in protocol-space units, not verified original CT millimetres; NSD tolerance is one protocol unit.

Some public table headers and report lines still said `HD95 (mm)`, `NSD@1mm`, `NSD@1 mm`, or `physical HD95 in mm` for Synapse. Those unit labels were wrong. The numeric values in those files were not changed in this update.

## Files whose Synapse unit labels were corrected in this update

Only the unit words were changed. Experimental numbers were left as they were.

- `research/paper_evidence_20260912/paper_tables/csv/Table1a_Synapse_reproduced.csv` (header `HD95 (mm)` → `HD95 (protocol units)`; `NSD@1mm` → `NSD@1 protocol unit`)
- `research/runs/synapse_v2_formal_3seed_comparison/FORMAL_COMPARISON_REPORT.md`
- `research/runs/synapse_v2_formal_3seed_comparison/FORMAL_COMPARISON_REPORT_ZH.md`
- `research/runs/synapse_v2_formal_3seed_comparison/PPT_TABLE.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E1_seed42_report.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E1_seed3407_report.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E1_seed2026_report.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E2_modify_2_seed42_report.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E2_modify_2_seed3407_report.md`
- `research/runs/synapse_v2_formal_3seed_comparison/E2_modify_2_seed2026_report.md`

A short pointer was also added at `research/runs/synapse_v2_formal_3seed_comparison/UNITS_NOTE.md`.

The corrected Table 7 file uses `protocol units` for the Synapse HD95 reporting-units cell.

## Files that still contain the old Synapse unit words, and why they were not edited

These paths were left unchanged on purpose. This note records them so the remaining labels are not hidden.

- `research/paper_evidence_20260912/paper_tables/csv/Table1b_Synapse_reported_baselines.csv` — HD95 values here are cited from the original papers (TransUNet, Swin-Unet), not from our Synapse v2 evaluator. Their unit label is left as the original papers reported it.
- `research/paper_evidence_20260912/paper_tables/csv/Table5_pretraining_ablation.csv` — this is the FractalDB / ImageNet / Scratch pretraining table (ACDC label-fraction setting in the evidence package), not the Synapse formal comparison. Its header was not treated as a Synapse formal-test label.
- `research/runs/synapse_v2_formal_3seed_comparison/method_mean_std.csv` and `per_seed_summary.csv` — machine-readable column names still include `test_mean_hd95_mm` and `test_mean_nsd_1mm`. Renaming those columns would break scripts. The values in those columns for Synapse are protocol units, despite the names.
- `research/protocols/synapse_v2/TRAINING_CONFIG.json` — the key `final_offline_metrics` still lists `HD95_mm` and `NSD_1mm` as metric names. This is a frozen protocol key, not a table header, and was not renamed.
- `research/paper_evidence_20260912/paper_tables/source_map/table_cell_source_map.csv` and `research/paper_evidence_20260912/paper_tables/BiUMamba_Final_Evidence_Tables_20260912.xlsx` — these freeze/source artefacts still describe or display the earlier headers and the old Table 7 Synapse rows. They were not regenerated.
- `research/runs/final_paper_tables_v2_20260906/paper_tables/csv/Table1a_Synapse_reproduced.csv` (and the copy of other tables in that older snapshot) — this is a historical 20260906 snapshot and was not rewritten.

`reproducibility/SOURCE_RECOVERY_AUDIT.md` was not edited.
