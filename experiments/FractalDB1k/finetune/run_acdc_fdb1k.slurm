#!/bin/bash
#SBATCH --job-name=acdc-fdb1k
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/acdc_fdb1k-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/acdc_fdb1k-%j.log
# Created 2026-12-07 JST for xuwen (approved by Betsy 2026-12-07 11:25-11:27 JST). Copy of
# acdc_label_fraction_seeds_20261127/run_acdc_label_fraction.slurm (FDB-60 jobs 1108380/1108383 (50%), 1144975/1144978 (100%)).
# One ACDC label-fraction run (25%, 50% or 100%) + isolated test evaluation, exactly as the FDB-60 runs.
# Only the init (FractalDB-1k B_sub300 epoch-90 encoder), trainer/evaluator copies (add that condition name),
# allowed seed/fraction values (42 and 25% added), output/log paths and a pre-training guard differ.
# Submit with --dependency=afterok:1225389 --export=ALL,SEED=<42|3407|2026>,FRACTION=<25|50|100>.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
NEW="$ROOT/finetune_fdb1k_prep_20261207"
TRAINER="$NEW/train_acdc25_fdb1k.py"
EVALUATOR="$NEW/evaluate_single_run_fdb1k.py"
GUARD="$NEW/guard_fdb1k_encoder.py"
DATA="$ROOT/datasets/ACDC_hf_preprocessed_train100"
IMAGENET="$ROOT/repos/E2_modify_2_synapse_v2_exec/pre_trained_weights/vmamba_small_e238_ema.pth"
PRETRAIN="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
FDB1K_CKPT="$ROOT/fractaldb1k_official_20261129/runs/pretrain_B_sub300_90ep_seed42_job1185067/pretrain/fractaldb1k_vmamba_encoder_epoch90.pth"
PROTOCOL_REL="research/protocols/acdc_fractaldb60_pilot_v1"
CONDITION=fractaldb1k_B_sub300
SEED=${SEED:?SEED required}
FRACTION=${FRACTION:?FRACTION required}
case "$SEED" in 42|3407|2026) ;; *) echo "bad SEED"; exit 72 ;; esac
case "$FRACTION" in 25|50|100) ;; *) echo "bad FRACTION"; exit 72 ;; esac
OUTPUT="$NEW/runs/acdc_${FRACTION}pct_${CONDITION}_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%FT%TZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
[ -f "$FDB1K_CKPT" ] || { echo "missing FDB-1k encoder $FDB1K_CKPT (pretraining did not reach epoch 90)"; exit 74; }
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${JOBDIR:-/tmp}/mplconfig_${SLURM_JOB_ID}"; mkdir -p "$MPLCONFIGDIR"
# ---- GUARD (new): FDB-1k encoder must load and match exactly like FDB-60; never fall back ----
(cd "$REPO" && CUDA_VISIBLE_DEVICES="" python "$GUARD" --dataset acdc --trainer "$TRAINER" \
  --fdb1k "$FDB1K_CKPT" --fdb60 "$PRETRAIN" --out "$OUTPUT/guard_fdb1k_encoder.json") 2>&1 | tee "$OUTPUT/guard.log"
date -u +%FT%TZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "condition=$CONDITION seed=$SEED label_fraction=$FRACTION epochs=300"
  echo "job_id=$SLURM_JOB_ID node=$(hostname)"
  echo "repo_commit=$(git -C "$REPO" rev-parse HEAD)"
  sha256sum "$TRAINER" "$EVALUATOR" "$IMAGENET" "$PRETRAIN" "$FDB1K_CKPT" \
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
  --imagenet-checkpoint "$IMAGENET" --fractaldb60-checkpoint "$PRETRAIN" --fractaldb1k-checkpoint "$FDB1K_CKPT" \
  2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" \
  "$OUTPUT/training/validation_history.json" > "$OUTPUT/SHA256SUMS.txt"
cd /tmp
python "$EVALUATOR" --repo-root "$REPO" --run-dir "$OUTPUT/training" \
  --condition "$CONDITION" --seed "$SEED" --fraction "$FRACTION" \
  --data-root "$DATA" --test-list "$REPO/$PROTOCOL_REL/splits/test_patients.txt" \
  --output-dir "$OUTPUT/isolated_test" 2>&1 | tee "$OUTPUT/isolated_test_console.log"
