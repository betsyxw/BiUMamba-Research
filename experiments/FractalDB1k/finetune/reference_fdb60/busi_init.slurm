#!/bin/bash
#SBATCH --job-name=busi-init
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/us_fractaldb_plan_20261128/logs/busi-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/us_fractaldb_plan_20261128/logs/busi-%x-%j.log
# DRAFT - NOT SUBMITTED. BUSI v1_clean, E2_modify_2 (BiUMamba), 300 ep, SEED=42, validation-only (NO test eval, test never constructed).
# Usage: INIT=fractaldb60|usfdb_a1a2|usfdb_ctrl ; for usfdb_* set PRETRAIN_JOB=<pretrain slurm job id> so the checkpoint path resolves.
# Mirrors busi_g4_single_20261127/run_busi_g4_single.slurm (staging to $JOBDIR); only the init and new trainer differ.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
D="$ROOT/us_fractaldb_plan_20261128"
SOURCE_REPO="$ROOT/repos/BUSI_v1_clean_exec"
SOURCE_DATA="$ROOT/datasets/Dataset_BUSI_with_GT"
ENV_PREFIX="$ROOT/envs/vmunet-py38"
SEED=42
INIT=${INIT:?INIT required}
case "$INIT" in
  fractaldb60) CKPT="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth" ;;
  usfdb_a1a2)  CKPT="$D/runs/pretrain_a1a2_seed42_job${PRETRAIN_JOB:?PRETRAIN_JOB required}/pretrain/fractaldb60_vmamba_encoder_epoch90.pth" ;;
  usfdb_ctrl)  CKPT="$D/runs/pretrain_ctrl_seed42_job${PRETRAIN_JOB:?PRETRAIN_JOB required}/pretrain/fractaldb60_vmamba_encoder_epoch90.pth" ;;
  *) echo "bad INIT"; exit 72 ;;
esac
[ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 74; }
OUTPUT="$D/runs/busi_${INIT}_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
if [ -z "${JOBDIR:-}" ] || [ ! -d "$JOBDIR" ]; then echo "JOBDIR unavailable"; exit 70; fi
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
STAGED_REPO="$JOBDIR/repo"; STAGED_DATA="$JOBDIR/Dataset_BUSI_with_GT"
cp -a "$SOURCE_REPO" "$STAGED_REPO"; cp -a "$SOURCE_DATA" "$STAGED_DATA"
cp "$D/train_busi_v1_clean_init.py" "$STAGED_REPO/experiments/BUSI_v1_clean/train_busi_v1_clean_init.py"
png_count=$(find "$STAGED_DATA" -type f -name '*.png' | wc -l)
[ "$png_count" -eq 1578 ] || { echo "Unexpected BUSI PNG count: $png_count"; exit 71; }
PROTOCOL="$STAGED_REPO/research/protocols/busi_v1_clean"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{ echo "init=$INIT"; echo "ckpt=$CKPT"; echo "ckpt_sha256=$(sha256sum "$CKPT" | awk '{print $1}')"; echo "seed=$SEED"; echo "job_id=$SLURM_JOB_ID"; echo "node=$(hostname)"
  echo "trainer_sha256=$(sha256sum "$D/train_busi_v1_clean_init.py" | awk '{print $1}')"; echo "clean_manifest_sha256=$(sha256sum "$PROTOCOL/clean_manifest.csv" | awk '{print $1}')"
  echo "png_count=$png_count"; echo "test_access_during_training=false"; echo "test_evaluation=not_run_by_this_launcher"; } > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT/gpu_info.txt"
cd "$STAGED_REPO"
export PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=0 python experiments/BUSI_v1_clean/train_busi_v1_clean_init.py \
  --method E2_modify_2 --epochs 300 --seed "$SEED" --work-dir "$OUTPUT/training" --data-root "$STAGED_DATA" --protocol-dir "$PROTOCOL" \
  --init-name "$INIT" --init-checkpoint "$CKPT" 2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" > "$OUTPUT/SHA256SUMS.txt"
