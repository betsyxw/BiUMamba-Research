#!/bin/bash
#SBATCH --job-name=busi-e2a100
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/busi_e2_a100_matched-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/busi_e2_a100_matched-%j.log
# Created 2026-11-29 for xuwen. BUSI v1_clean, E2_modify_2 (BiUMamba, scan_fusion=grouped_2d_bidirectional_sum), 300 epochs,
# A100 matched-hardware control for G4-Single jobs 1131142/43/44. Copy of busi_g4_single_20261127/run_busi_g4_single.slurm:
# only method, job/log/output names, snapshot source path, and removal of the post-training test evaluation differ.
# Train+val only: the test set is never constructed (training_summary test_dataset_constructed=false).
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
NEW="$ROOT/busi_e2_a100_matched_20261129"
SOURCE_REPO="$NEW/repo"
SOURCE_DATA="$ROOT/datasets/Dataset_BUSI_with_GT"
ENV_PREFIX="$ROOT/envs/vmunet-py38"
SEED=${SEED:?SEED required}
case "$SEED" in 42|3407|2026) ;; *) echo "bad SEED"; exit 72 ;; esac
METHOD=E2_modify_2
OUTPUT="$NEW/runs/e2_modify_2_busi_v1_clean_full300_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
if [ -z "${JOBDIR:-}" ] || [ ! -d "$JOBDIR" ]; then echo "JOBDIR unavailable"; exit 70; fi
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
STAGED_REPO="$JOBDIR/repo"
STAGED_DATA="$JOBDIR/Dataset_BUSI_with_GT"
cp -a "$SOURCE_REPO" "$STAGED_REPO"
cp -a "$SOURCE_DATA" "$STAGED_DATA"
png_count=$(find "$STAGED_DATA" -type f -name '*.png' | wc -l)
if [ "$png_count" -ne 1578 ]; then echo "Unexpected BUSI PNG count: $png_count"; exit 71; fi
PROTOCOL="$STAGED_REPO/research/protocols/busi_v1_clean"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "Author: xuwen"; echo "Affiliation: Japan Advanced Institute of Science and Technology (JAIST)"
  echo "method=$METHOD"; echo "scan_fusion=grouped_2d_bidirectional_sum"; echo "protocol=busi_v1_clean"; echo "seed=$SEED"; echo "epochs=300"
  echo "job_id=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "base_source_commit=$(cat "$NEW/reference_originals/BUSI_v1_clean_exec_HEAD.txt")"
  echo "trainer_sha256=$(sha256sum "$SOURCE_REPO/experiments/BUSI_v1_clean/train_busi_v1_clean.py" | awk '{print $1}')"
  echo "vmamba_sha256=$(sha256sum "$SOURCE_REPO/models/vmunet/vmamba.py" | awk '{print $1}')"
  echo "vmunet_sha256=$(sha256sum "$SOURCE_REPO/models/vmunet/vmunet.py" | awk '{print $1}')"
  echo "pretrained_sha256=$(sha256sum "$(readlink -f "$SOURCE_REPO/pre_trained_weights/vmamba_small_e238_ema.pth")" | awk '{print $1}')"
  echo "clean_manifest_sha256=$(sha256sum "$SOURCE_REPO/research/protocols/busi_v1_clean/clean_manifest.csv" | awk '{print $1}')"
  echo "png_count=$png_count"; echo "test_access_during_training=false"
} > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT/gpu_info.txt"
cd "$STAGED_REPO"
export PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=0 python experiments/BUSI_v1_clean/train_busi_v1_clean.py \
  --method "$METHOD" --epochs 300 --seed "$SEED" --work-dir "$OUTPUT/training" --data-root "$STAGED_DATA" --protocol-dir "$PROTOCOL" \
  2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" > "$OUTPUT/SHA256SUMS.txt"
