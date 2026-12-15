#!/bin/bash
#SBATCH --job-name=busi-fdb1k
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/busi-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/busi-%x-%j.log
# Created 2026-12-07 JST for xuwen (approved by Betsy 2026-12-07 11:25-11:27 JST). BUSI v1_clean, E2_modify_2 (BiUMamba), 300 ep,
# validation-only (NO test eval, test never constructed). Copy of us_fractaldb_plan_20261128/busi_init.slurm (INIT=fractaldb60 branch);
# only the init (FractalDB-1k B_sub300 epoch-90 encoder), trainer copy (adds init-name fractaldb1k_B_sub300), SEED parameter
# (42|3407|2026), output/log paths and a pre-training guard differ. Submit with --dependency=afterok:1225389 --export=ALL,SEED=<seed>.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
D="$ROOT/finetune_fdb1k_prep_20261207"
SOURCE_REPO="$ROOT/repos/BUSI_v1_clean_exec"
SOURCE_DATA="$ROOT/datasets/Dataset_BUSI_with_GT"
ENV_PREFIX="$ROOT/envs/vmunet-py38"
GUARD="$D/guard_fdb1k_encoder.py"
FDB60_CKPT="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
SEED=${SEED:?SEED required}
case "$SEED" in 42|3407|2026) ;; *) echo "bad SEED"; exit 72 ;; esac
INIT=fractaldb1k_B_sub300
CKPT="$ROOT/fractaldb1k_official_20261129/runs/pretrain_B_sub300_90ep_seed42_job1185067/pretrain/fractaldb1k_vmamba_encoder_epoch90.pth"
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
cp "$D/train_busi_v1_clean_init_fdb1k.py" "$STAGED_REPO/experiments/BUSI_v1_clean/train_busi_v1_clean_init.py"
png_count=$(find "$STAGED_DATA" -type f -name '*.png' | wc -l)
[ "$png_count" -eq 1578 ] || { echo "Unexpected BUSI PNG count: $png_count"; exit 71; }
# ---- GUARD (new): FDB-1k encoder must load and match exactly like FDB-60; never fall back ----
(cd "$STAGED_REPO" && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python "$GUARD" --dataset busi --trainer "$D/train_busi_v1_clean_init_fdb1k.py" \
  --fdb1k "$CKPT" --fdb60 "$FDB60_CKPT" --out "$OUTPUT/guard_fdb1k_encoder.json") 2>&1 | tee "$OUTPUT/guard.log"
PROTOCOL="$STAGED_REPO/research/protocols/busi_v1_clean"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{ echo "init=$INIT"; echo "ckpt=$CKPT"; echo "ckpt_sha256=$(sha256sum "$CKPT" | awk '{print $1}')"; echo "seed=$SEED"; echo "job_id=$SLURM_JOB_ID"; echo "node=$(hostname)"
  echo "trainer_sha256=$(sha256sum "$D/train_busi_v1_clean_init_fdb1k.py" | awk '{print $1}')"; echo "clean_manifest_sha256=$(sha256sum "$PROTOCOL/clean_manifest.csv" | awk '{print $1}')"
  echo "png_count=$png_count"; echo "test_access_during_training=false"; echo "test_evaluation=not_run_by_this_launcher"; } > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT/gpu_info.txt"
cd "$STAGED_REPO"
export PYTHONDONTWRITEBYTECODE=1
PYTHONHASHSEED=$SEED CUDA_VISIBLE_DEVICES=0 python experiments/BUSI_v1_clean/train_busi_v1_clean_init.py \
  --method E2_modify_2 --epochs 300 --seed "$SEED" --work-dir "$OUTPUT/training" --data-root "$STAGED_DATA" --protocol-dir "$PROTOCOL" \
  --init-name "$INIT" --init-checkpoint "$CKPT" 2>&1 | tee "$OUTPUT/console.log"
sha256sum "$OUTPUT/training/checkpoints/best_validation.pth" "$OUTPUT/training/training_summary.json" > "$OUTPUT/SHA256SUMS.txt"
