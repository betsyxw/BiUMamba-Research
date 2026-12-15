#!/bin/bash
#SBATCH --job-name=acdc-lf
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/acdc_label_fraction_seeds-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/acdc_label_fraction_seeds-%j.log
# Created 2026-11-27 for xuwen. One ACDC label-fraction run (50% or 100%) + isolated test evaluation.
# Same protocol as the seed-42 RunPod extension (run_runpod_extension.sh): train_acdc25.py, 300 epochs,
# --label-fraction, both init checkpoints passed (only the selected condition is used).
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
NEW="$ROOT/acdc_label_fraction_seeds_20261127"
TRAINER="$NEW/train_acdc25.py"
EVALUATOR="$NEW/evaluate_single_run.py"
DATA="$ROOT/datasets/ACDC_hf_preprocessed_train100"
IMAGENET="$ROOT/repos/E2_modify_2_synapse_v2_exec/pre_trained_weights/vmamba_small_e238_ema.pth"
PRETRAIN="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
PROTOCOL_REL="research/protocols/acdc_fractaldb60_pilot_v1"
CONDITION=${CONDITION:?CONDITION required}
SEED=${SEED:?SEED required}
FRACTION=${FRACTION:?FRACTION required}
case "$CONDITION" in scratch|imagenet|fractaldb60) ;; *) echo "bad CONDITION"; exit 72 ;; esac
case "$SEED" in 3407|2026) ;; *) echo "bad SEED"; exit 72 ;; esac
case "$FRACTION" in 50|100) ;; *) echo "bad FRACTION"; exit 72 ;; esac
OUTPUT="$NEW/runs/${FRACTION}pct_${CONDITION}_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%FT%TZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${JOBDIR:-/tmp}/mplconfig_${SLURM_JOB_ID}"; mkdir -p "$MPLCONFIGDIR"
date -u +%FT%TZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "condition=$CONDITION seed=$SEED label_fraction=$FRACTION epochs=300"
  echo "job_id=$SLURM_JOB_ID node=$(hostname)"
  echo "repo_commit=$(git -C "$REPO" rev-parse HEAD)"
  sha256sum "$TRAINER" "$EVALUATOR" "$IMAGENET" "$PRETRAIN" \
    "$REPO/$PROTOCOL_REL/splits/train_patients_${FRACTION}pct.txt" \
    "$REPO/$PROTOCOL_REL/splits/validation_patients.txt" \
    "$REPO/$PROTOCOL_REL/splits/test_patients.txt" \
    "$REPO/$PROTOCOL_REL/EXTENSION_CONFIG.json" "$REPO/$PROTOCOL_REL/README.md" \
    "$REPO/research/protocols/acdc_v1/frozen_augmentation.py"
  echo "test_access_during_training=false"
} > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$OUTPUT/gpu_info.txt"
cd "$REPO"
python "$TRAINER" \
  --condition "$CONDITION" --label-fraction "$FRACTION" --epochs 300 --seed "$SEED" \
  --work-dir "$OUTPUT/training" --data-root "$DATA" --protocol-dir "$PROTOCOL_REL" \
  --imagenet-checkpoint "$IMAGENET" --fractaldb60-checkpoint "$PRETRAIN" \
  2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" \
  "$OUTPUT/training/validation_history.json" > "$OUTPUT/SHA256SUMS.txt"
cd /tmp
python "$EVALUATOR" --repo-root "$REPO" --run-dir "$OUTPUT/training" \
  --condition "$CONDITION" --seed "$SEED" --fraction "$FRACTION" \
  --data-root "$DATA" --test-list "$REPO/$PROTOCOL_REL/splits/test_patients.txt" \
  --output-dir "$OUTPUT/isolated_test" 2>&1 | tee "$OUTPUT/isolated_test_console.log"
