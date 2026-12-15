#!/bin/bash
#SBATCH --job-name=busi-bl-e2-42
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/busi_bl_e2_seed42-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/busi_bl_e2_seed42-%j.log
# PREPARED 2026-11-28 (JST) for xuwen. NOT SUBMITTED. Submit only with explicit approval.
# EXTENSION experiment (not main table): BiUMamba (E2_modify_2) + Kervadec-2019 surface loss, BUSI v1_clean, seed 42, 300 epochs.
# Copied from research/hakusan/busi_e2_modify_2_full300.slurm and busi_g4_single_20261127/run_busi_g4_single.slurm.
# TRAINING + VALIDATION ONLY. No test evaluation here (test is evaluated once, after all choices are frozen; see PROTOCOL.md).
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
BL="$ROOT/busi_boundary_loss_20261128"
SOURCE_REPO="$BL/repo"
SOURCE_DATA="$ROOT/datasets/Dataset_BUSI_with_GT"
ENV_PREFIX="$ROOT/envs/vmunet-py38"
SEED=42
METHOD=E2_modify_2
OUTPUT="$BL/runs/e2_modify_2_bl_busi_v1_clean_full300_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
if [ -z "${JOBDIR:-}" ] || [ ! -d "$JOBDIR" ]; then echo "JOBDIR unavailable"; exit 70; fi
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
STAGED_REPO="$JOBDIR/repo"
STAGED_DATA="$JOBDIR/Dataset_BUSI_with_GT"
cp -aL "$SOURCE_REPO" "$STAGED_REPO"
cp -a "$SOURCE_DATA" "$STAGED_DATA"
png_count=$(find "$STAGED_DATA" -type f -name '*.png' | wc -l)
if [ "$png_count" -ne 1578 ]; then echo "Unexpected BUSI PNG count: $png_count"; exit 71; fi
PROTOCOL="$STAGED_REPO/research/protocols/busi_v1_clean"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "Author: xuwen"; echo "Affiliation: Japan Advanced Institute of Science and Technology (JAIST)"
  echo "method=$METHOD"; echo "extension=kervadec2019_surface_loss (not main table)"; echo "protocol=busi_v1_clean"; echo "seed=$SEED"; echo "epochs=300"
  echo "job_id=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "base_source_commit=ff97fe283118f1c6a845c35a26a1703c37b134a2 (repos/BUSI_v1_clean_exec + uncommitted BUSI files)"
  echo "trainer_sha256=$(sha256sum "$SOURCE_REPO/experiments/BUSI_v1_clean_boundary/train_busi_v1_clean_bl.py" | awk '{print $1}')"
  echo "boundary_loss_sha256=$(sha256sum "$SOURCE_REPO/experiments/BUSI_v1_clean_boundary/boundary_loss.py" | awk '{print $1}')"
  echo "bl_config_sha256=$(sha256sum "$SOURCE_REPO/experiments/BUSI_v1_clean_boundary/config_busi_v1_clean_bl.py" | awk '{print $1}')"
  echo "vmamba_sha256=$(sha256sum "$SOURCE_REPO/models/vmunet/vmamba.py" | awk '{print $1}')"
  echo "pretrained_sha256=$(sha256sum "$(readlink -f "$SOURCE_REPO/pre_trained_weights/vmamba_small_e238_ema.pth")" | awk '{print $1}')"
  echo "clean_manifest_sha256=$(sha256sum "$SOURCE_REPO/research/protocols/busi_v1_clean/clean_manifest.csv" | awk '{print $1}')"
  echo "png_count=$png_count"; echo "test_access_during_training=false"
} > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT/gpu_info.txt"
cd "$STAGED_REPO"
export PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=0 python experiments/BUSI_v1_clean_boundary/train_busi_v1_clean_bl.py \
  --method "$METHOD" --epochs 300 --seed "$SEED" --work-dir "$OUTPUT/training" --data-root "$STAGED_DATA" --protocol-dir "$PROTOCOL" \
  2>&1 | tee "$OUTPUT/console.log"
exit "${PIPESTATUS[0]}"
