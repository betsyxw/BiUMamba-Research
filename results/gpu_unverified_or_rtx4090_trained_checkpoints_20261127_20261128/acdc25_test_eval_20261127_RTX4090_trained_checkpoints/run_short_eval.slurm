#!/bin/bash
#SBATCH --job-name=biu-short-eval
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=00:45:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/short_eval_20261127-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/short_eval_20261127-%j.log
# Created 2026-11-27 for xuwen. Part 1: ACDC 25% isolated test of 6 checkpoints (seeds 3407/2026).
# Part 2: G4-Single numerical equivalence (Sept patched vs Phase-2 frozen). Reads existing code read-only.
set -uo pipefail
ROOT=/home/s2530007/BiUMamba
EVAL_DIR="$ROOT/acdc25_test_eval_20261127"
EQ_DIR="$ROOT/g4_equivalence_20261127"
ACDC_REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
WEIGHTS="$ROOT/repos/E2_modify_2_synapse_v2_exec/pre_trained_weights/vmamba_small_e238_ema.pth"
ACDC_OUT="$EVAL_DIR/results_job${SLURM_JOB_ID}"
EQ_OUT="$EQ_DIR/results_job${SLURM_JOB_ID}"
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export MPLCONFIGDIR="${JOBDIR:-/tmp}/mplconfig_${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
sha256sum "$EVAL_DIR/evaluate_acdc25_seeds.py" "$EQ_DIR/g4_dump.py" "$EQ_DIR/g4_compare.py" "$0" 2>/dev/null

echo "=== Part 1: ACDC 25% isolated test (seeds 3407 2026) ==="
cd /tmp
python "$EVAL_DIR/evaluate_acdc25_seeds.py" \
  --repo-root "$ACDC_REPO" \
  --data-root "$ROOT/datasets/ACDC_hf_preprocessed_train100" \
  --test-list "$ACDC_REPO/research/protocols/acdc_fractaldb60_pilot_v1/splits/test_patients.txt" \
  --checkpoint-root "$EVAL_DIR/checkpoints" \
  --output-dir "$ACDC_OUT" \
  --seeds 3407 2026 --batch-size 32 --nsd-tolerance-mm 1.0
ACDC_RC=$?
echo "ACDC_RC=$ACDC_RC"

echo "=== Part 2: G4-Single equivalence ==="
mkdir -p "$EQ_OUT"
python "$EQ_DIR/g4_dump.py" --impl sept --repo "$ROOT/repos/scan_ablation_20260906_v1" --weights "$WEIGHTS" --out-dir "$EQ_OUT"
SEPT_RC=$?
PH2_RC=99; CMP_RC=99
if [ "$SEPT_RC" -eq 0 ]; then
  python "$EQ_DIR/g4_dump.py" --impl phase2 --repo "$ROOT/repos/phase2_scan_budget_frozen_20261125" --weights "$WEIGHTS" --out-dir "$EQ_OUT"
  PH2_RC=$?
fi
if [ "$PH2_RC" -eq 0 ]; then
  cd /tmp && python "$EQ_DIR/g4_compare.py" "$EQ_OUT"
  CMP_RC=$?
fi
echo "SEPT_RC=$SEPT_RC PH2_RC=$PH2_RC CMP_RC=$CMP_RC"
printf 'ACDC_RC=%s\nSEPT_RC=%s\nPH2_RC=%s\nCMP_RC=%s\n' "$ACDC_RC" "$SEPT_RC" "$PH2_RC" "$CMP_RC" > "$EQ_OUT/EXIT_CODES.txt"
echo "end=$(date -u +%FT%TZ)"
[ "$ACDC_RC" -eq 0 ] && [ "$CMP_RC" -eq 0 ]
