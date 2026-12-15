#!/bin/bash
#SBATCH --job-name=busi-fdb1k
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/busi-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/busi-%x-%j.log
# DO NOT SUBMIT without Betsy's approval (prepared 2026-11-29 JST, UNTESTED). FractalDB-1k official, version A or B. BUSI v1_clean, E2_modify_2 (BiUMamba), 300 ep, SEED=42,
# validation-only (NO test eval, test never constructed). Copy of stage-1 busi_init.slurm; only init checkpoint, trainer copy
# (adds init-names fractaldb1k_A_full1m / fractaldb1k_B_sub300) and output paths differ.
# Usage: --export=ALL,VERSION=A|B,PRETRAIN_JOB=<FIRST pretrain job id>[,EPOCHS=<non-default epochs>]
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/fractaldb1k_official_20261129"
SOURCE_REPO="$ROOT/repos/BUSI_v1_clean_exec"
SOURCE_DATA="$ROOT/datasets/Dataset_BUSI_with_GT"
ENV_PREFIX="$ROOT/envs/vmunet-py38"
SEED=42
VERSION=${VERSION:?VERSION required (A or B)}
case "$VERSION" in A) INIT=fractaldb1k_A_full1m; TAG=A_full1m; EP=${EPOCHS:-28};; B) INIT=fractaldb1k_B_sub300; TAG=B_sub300; EP=${EPOCHS:-90};; *) echo "VERSION must be A or B"; exit 2;; esac
CKPT="$N/runs/pretrain_${TAG}_${EP}ep_seed42_job${PRETRAIN_JOB:?PRETRAIN_JOB required}/pretrain/fractaldb1k_vmamba_encoder_epoch${EP}.pth"
[ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 74; }
OUTPUT="$N/runs/busi_${INIT}_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"
finish() { code=$?; trap - EXIT; echo "$code" > "$OUTPUT/EXIT_CODE.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/FINISHED_UTC.txt"; sync; exit "$code"; }
trap finish EXIT
if [ -z "${JOBDIR:-}" ] || [ ! -d "$JOBDIR" ]; then echo "JOBDIR unavailable"; exit 70; fi
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
STAGED_REPO="$JOBDIR/repo"; STAGED_DATA="$JOBDIR/Dataset_BUSI_with_GT"
cp -a "$SOURCE_REPO" "$STAGED_REPO"; cp -a "$SOURCE_DATA" "$STAGED_DATA"
cp "$N/train_busi_v1_clean_init_fdb1k.py" "$STAGED_REPO/experiments/BUSI_v1_clean/train_busi_v1_clean_init.py"
png_count=$(find "$STAGED_DATA" -type f -name '*.png' | wc -l)
[ "$png_count" -eq 1578 ] || { echo "Unexpected BUSI PNG count: $png_count"; exit 71; }
PROTOCOL="$STAGED_REPO/research/protocols/busi_v1_clean"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{ echo "init=$INIT"; echo "ckpt=$CKPT"; echo "ckpt_sha256=$(sha256sum "$CKPT" | awk '{print $1}')"; echo "seed=$SEED"; echo "job_id=$SLURM_JOB_ID"; echo "node=$(hostname)"
  echo "trainer_sha256=$(sha256sum "$N/train_busi_v1_clean_init_fdb1k.py" | awk '{print $1}')"; echo "clean_manifest_sha256=$(sha256sum "$PROTOCOL/clean_manifest.csv" | awk '{print $1}')"
  echo "png_count=$png_count"; echo "test_access_during_training=false"; echo "test_evaluation=not_run_by_this_launcher"; } > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT/gpu_info.txt"
cd "$STAGED_REPO"
export PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=0 python experiments/BUSI_v1_clean/train_busi_v1_clean_init.py \
  --method E2_modify_2 --epochs 300 --seed "$SEED" --work-dir "$OUTPUT/training" --data-root "$STAGED_DATA" --protocol-dir "$PROTOCOL" \
  --init-name "$INIT" --init-checkpoint "$CKPT" 2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" > "$OUTPUT/SHA256SUMS.txt"
