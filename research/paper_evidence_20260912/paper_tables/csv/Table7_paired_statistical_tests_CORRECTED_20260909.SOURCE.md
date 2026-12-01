# Source of each number in Table7_paired_statistical_tests_CORRECTED_20260909.csv

Date: 2026-12-01 (JST, Asia/Tokyo)

No new statistics were computed for this file. Every Synapse value is copied from an existing authoritative file. ACDC and BUSI rows are copied unchanged from the old Table 7 CSV.

## Shared Synapse settings (all three Synapse rows)

| Field | Value in the corrected CSV | Source |
|---|---|---|
| Independent units (n) | 12 | `research/hakusan/STEP20_CORRECTION_REPORT_20260909.md` (twelve case means) |
| Selected paired test | paired t-test | Same report: "All three Synapse metrics select paired t-test." |
| Bootstrap | 10,000 patient resamples, seed 20260909 | Same report, section "Corrected patient-level paired analysis" |
| Seed handling | Average organs within each case, then average the three seeds within each model and case | Same report, same section |

The descriptive means also match `research/runs/synapse_v2_formal_3seed_comparison/method_mean_std.csv` when that file's proportions are written as percentages (or HD95 left in the same numeric units) and rounded to the four decimal places printed in the Step 20 report. The four-decimal forms below are taken from the Step 20 report, not recomputed here.

`research/runs/synapse_v2_formal_3seed_comparison/per_seed_summary.csv` holds the per-seed test values that feed those three-seed means. It is a source of the run-level records, not a source of the patient-level paired tests.

Two-decimal manuscript-style means (Dice 76.84 / 76.66, HD95 32.13 / 33.12) appear in `research/runs/synapse_v2_formal_3seed_comparison/FORMAL_COMPARISON_REPORT.md` and in `Table1a_Synapse_reproduced.csv`. They are rounded forms of the same descriptive means. The corrected Table 7 uses the four-decimal forms printed in the Step 20 report.

## Synapse, Dice (primary)

| Field | Value | Source |
|---|---|---|
| Reporting units | Percentage points | Same column as the old Table 7; the Step 20 report labels the difference as "percentage points" |
| E1 mean | 76.8427 | Step 20 report, "Corrected descriptive results", E1 Dice (%) |
| BiUMamba mean | 76.6620 | Step 20 report, same table, E2_modify_2 / BiUMamba Dice (%) |
| Paired difference (BiUMamba − E1) | -0.18072 | Step 20 report, "Corrected patient-level paired analysis", Dice |
| Bootstrap 95% CI | [-1.00645, +0.70612] | Same table |
| Raw p | 0.697696 | Same table |
| Holm-adjusted p | 1.000000 | Same table (Holm family: three overall metrics) |
| Effect size | Cohen's dz = -0.115114 | Same table |

## Synapse, HD95 (secondary)

| Field | Value | Source |
|---|---|---|
| Reporting units | protocol units | Step 20 report: "HD95 is in protocol-space units, not verified original CT millimetres." The old CSV said "mm"; that label was wrong for Synapse. |
| E1 mean | 32.1289 | Step 20 report, "Corrected descriptive results", E1 HD95 (protocol units) |
| BiUMamba mean | 33.1240 | Step 20 report, same table |
| Paired difference (BiUMamba − E1) | +0.99505 | Step 20 report, paired analysis table |
| Bootstrap 95% CI | [-0.74899, +2.70181] | Same table |
| Raw p | 0.300065 | Same table |
| Holm-adjusted p | 0.900196 | Same table |
| Effect size | Cohen's dz = +0.313938 | Same table |

## Synapse, NSD (secondary)

| Field | Value | Source |
|---|---|---|
| Reporting units | Percentage points | Same column as the old Table 7; the Step 20 report labels NSD as "%" and the difference as "percentage points" |
| E1 mean | 71.5911 | Step 20 report, "Corrected descriptive results", E1 NSD (%) |
| BiUMamba mean | 71.5904 | Step 20 report, same table |
| Paired difference (BiUMamba − E1) | -0.00069 | Step 20 report, paired analysis table |
| Bootstrap 95% CI | [-0.75680, +0.83275] | Same table |
| Raw p | 0.998731 | Same table |
| Holm-adjusted p | 1.000000 | Same table |
| Effect size | Cohen's dz = -0.000470 | Same table |

The Step 20 report also gives Wilcoxon sensitivity p-values. Those values are not columns in Table 7, so they are not added here.

## ACDC and BUSI rows

All ACDC and BUSI fields are copied unchanged from `Table7_paired_statistical_tests.csv`. The Step 20 report states that ACDC and BUSI statistics are unchanged. No cell in those six rows was recomputed.
