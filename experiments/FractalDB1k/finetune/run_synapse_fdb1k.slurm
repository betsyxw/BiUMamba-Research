#!/bin/bash
#SBATCH --job-name=syn-fdb1k
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/synapse_fdb1k-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/finetune_fdb1k_prep_20261207/logs/synapse_fdb1k-%j.log
# Created 2026-12-07 JST for xuwen (approved by Betsy 2026-12-07 11:25-11:27 JST). Copy of
# synapse_transfer_seeds_20261127/run_condition.slurm (FDB-60 jobs 1107923/1107926; seed 42 = 903186). Only the init
# (FractalDB-1k B_sub300 epoch-90 encoder instead of FractalDB-60), trainer copy (adds that condition), output/log paths
# and a pre-training guard differ. Submit with --dependency=afterok:1225389 --export=ALL,SEED=<42|3407|2026>.

set -euo pipefail

ROOT=/home/s2530007/BiUMamba
SOURCE_REPO="$ROOT/repos/E2_modify_2_synapse_v2_exec"
PLAN_DIR="$ROOT/finetune_fdb1k_prep_20261207"
TRAINER="$PLAN_DIR/train_synapse_transfer_fdb1k.py"
GUARD="$PLAN_DIR/guard_fdb1k_encoder.py"
SOURCE_DATA="$ROOT/datasets/Synapse/train_npz"
IMAGENET_CKPT="$SOURCE_REPO/pre_trained_weights/vmamba_small_e238_ema.pth"
FRACTAL_CKPT="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
FDB1K_CKPT="$ROOT/fractaldb1k_official_20261129/runs/pretrain_B_sub300_90ep_seed42_job1185067/pretrain/fractaldb1k_vmamba_encoder_epoch90.pth"
CONDITION=fractaldb1k_B_sub300
SEED=${SEED:?SEED required}

case "$SEED" in
  42|3407|2026) ;;
  *) echo "Unsupported seed: $SEED"; exit 72 ;;
esac

OUTPUT="$PLAN_DIR/runs/synapse_transfer_${CONDITION}_seed${SEED}_job${SLURM_JOB_ID}"
[ ! -e "$OUTPUT" ] || { echo "Refusing to reuse $OUTPUT"; exit 73; }
mkdir -p "$OUTPUT"

finish() {
  code=$?
  trap - EXIT
  echo "$code" > "$OUTPUT/EXIT_CODE.txt"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/FINISHED_UTC.txt"
  sync
  exit "$code"
}
trap finish EXIT

[ -f "$FDB1K_CKPT" ] || { echo "missing FDB-1k encoder $FDB1K_CKPT (pretraining did not reach epoch 90)"; exit 74; }
[ -n "${JOBDIR:-}" ] && [ -d "$JOBDIR" ] || { echo "JOBDIR unavailable"; exit 70; }
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"

STAGED_REPO="$JOBDIR/repo"
STAGED_DATA="$JOBDIR/train_npz"
cp -a "$SOURCE_REPO" "$STAGED_REPO"
cp -aL "$SOURCE_DATA" "$STAGED_DATA"
train_count=$(find "$STAGED_DATA" -maxdepth 1 -type f -name '*.npz' | wc -l)
[ "$train_count" -eq 2211 ] || { echo "Unexpected staged count: $train_count"; exit 71; }

# ---- GUARD (new): FDB-1k encoder must load and match exactly like FDB-60; never fall back ----
(cd "$STAGED_REPO" && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python "$GUARD" --dataset synapse --trainer "$TRAINER" \
  --fdb1k "$FDB1K_CKPT" --fdb60 "$FRACTAL_CKPT" --out "$OUTPUT/guard_fdb1k_encoder.json") 2>&1 | tee "$OUTPUT/guard.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "GUARD failed"; exit 75; }

PROTOCOL="$STAGED_REPO/research/protocols/synapse_v2"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "research_author=xuwen"
  echo "affiliation=Japan Advanced Institute of Science and Technology (JAIST)"
  echo "protocol=synapse_transfer_initialization_v1"
  echo "base_protocol=synapse_v2"
  echo "model=E2_modify_2_grouped_2d_bidirectional_sum"
  echo "condition=$CONDITION seed=$SEED epochs=300"
  echo "experiment_role=fdb1k_transfer_initialization_comparison"
  echo "job_id=$SLURM_JOB_ID node=$(hostname)"
  echo "source_commit=$(git -C "$SOURCE_REPO" rev-parse HEAD)"
  echo "trainer_sha256=$(sha256sum "$TRAINER" | awk '{print $1}')"
  echo "vmamba_sha256=$(sha256sum "$SOURCE_REPO/models/vmunet/vmamba.py" | awk '{print $1}')"
  echo "config_sha256=$(sha256sum "$SOURCE_REPO/configs/config_setting_synapse.py" | awk '{print $1}')"
  echo "imagenet_checkpoint_sha256=$(sha256sum "$IMAGENET_CKPT" | awk '{print $1}')"
  echo "fractaldb60_checkpoint_sha256=$(sha256sum "$FRACTAL_CKPT" | awk '{print $1}')"
  echo "fractaldb1k_checkpoint=$FDB1K_CKPT"
  echo "fractaldb1k_checkpoint_sha256=$(sha256sum "$FDB1K_CKPT" | awk '{print $1}')"
  echo "staged_train_npz_count=$train_count"
  echo "test_access_during_training=false"
} > "$OUTPUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$OUTPUT/gpu_info.txt"

cd "$STAGED_REPO"
PYTHONHASHSEED="$SEED" CUDA_VISIBLE_DEVICES=0 python "$TRAINER" \
  --condition "$CONDITION" \
  --epochs 300 \
  --seed "$SEED" \
  --work-dir "$OUTPUT/training" \
  --train-npz "$STAGED_DATA" \
  --protocol-dir "$PROTOCOL" \
  --imagenet-checkpoint "$IMAGENET_CKPT" \
  --fractaldb60-checkpoint "$FRACTAL_CKPT" \
  --fractaldb1k-checkpoint "$FDB1K_CKPT" \
  2>&1 | tee "$OUTPUT/console.log"

exit "${PIPESTATUS[0]}"
