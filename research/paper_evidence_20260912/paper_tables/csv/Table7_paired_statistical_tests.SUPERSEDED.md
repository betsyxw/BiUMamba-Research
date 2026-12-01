# SUPERSEDED: Table7_paired_statistical_tests.csv (Synapse rows)

Date of this notice: 2026-12-01 (JST, Asia/Tokyo)

## Status

The file `Table7_paired_statistical_tests.csv` in this folder is **superseded for its Synapse rows**.

This notice does not delete or rewrite that file. The old path is left in place because other repository files still refer to it:

- `research/paper_evidence_20260912/repro_scripts/build_paper_evidence_freeze.py`
- `research/paper_evidence_20260912/repro_scripts/build_final_evidence_workbook.mjs`
- `research/paper_evidence_20260912/paper_tables/source_map/table_cell_source_map.csv`

Please use the corrected file for Synapse statistics:

- `Table7_paired_statistical_tests_CORRECTED_20260909.csv`
- Source notes: `Table7_paired_statistical_tests_CORRECTED_20260909.SOURCE.md`

## Why the Synapse rows are stale

The Synapse rows in the old CSV still report E1 Dice 77.73 and BiUMamba Dice 77.54, with HD95 labelled as millimetres (24.59 / 25.57). Those values come from an earlier Step 20 aggregation. That aggregation kept only rows with status "ok" and dropped six valid single-empty gallbladder penalty rows (Dice = 0, NSD = 0, and the stored volume-diagonal HD95 penalty).

The cause and the corrected statistics are documented in:

- `research/hakusan/STEP20_CORRECTION_REPORT_20260909.md`

The ACDC and BUSI rows in the old CSV were not part of that Synapse correction. They are unchanged in the corrected file.

## What to cite

For Synapse patient-level paired tests, cite the corrected CSV and the 20260909 Step 20 report, not the Synapse rows of the old CSV.
