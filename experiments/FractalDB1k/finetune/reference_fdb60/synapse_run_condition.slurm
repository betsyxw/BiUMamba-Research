#!/bin/bash
#SBATCH --job-name=syn-xfer
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/synapse_transfer_initialization-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/synapse_transfer_initialization-%j.log

set -euo pipefail

ROOT=/home/s2530007/BiUMamba
SOURCE_REPO="$ROOT/repos/E2_modify_2_synapse_v2_exec"
PLAN_DIR="$ROOT/synapse_transfer_seeds_20261127"
TRAINER="$PLAN_DIR/train_synapse_transfer.py"
SOURCE_DATA="$ROOT/datasets/Synapse/train_npz"
IMAGENET_CKPT="$SOURCE_REPO/pre_trained_weights/vmamba_small_e238_ema.pth"
FRACTAL_CKPT="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
CONDITION=${CONDITION:?CONDITION required}
SEED=${SEED:?SEED required}

case "$CONDITION" in
  scratch|imagenet|fractaldb60) ;;
  *) echo "Unsupported condition: $CONDITION"; exit 72 ;;
esac
case "$SEED" in
  42|3407|2026) ;;
  *) echo "Unsupported seed: $SEED"; exit 72 ;;
esac

OUTPUT="$ROOT/runs/synapse_transfer_${CONDITION}_seed${SEED}_20261026_hakusan_${SLURM_JOB_ID}"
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

[ -n "${JOBDIR:-}" ] && [ -d "$JOBDIR" ] || { echo "JOBDIR unavailable"; exit 70; }
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"

STAGED_REPO="$JOBDIR/repo"
STAGED_DATA="$JOBDIR/train_npz"
cp -a "$SOURCE_REPO" "$STAGED_REPO"
cp -aL "$SOURCE_DATA" "$STAGED_DATA"
train_count=$(find "$STAGED_DATA" -maxdepth 1 -type f -name '*.npz' | wc -l)
[ "$train_count" -eq 2211 ] || { echo "Unexpected staged count: $train_count"; exit 71; }

PROTOCOL="$STAGED_REPO/research/protocols/synapse_v2"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUTPUT/STARTED_UTC.txt"
{
  echo "research_author=xuwen"
  echo "affiliation=Japan Advanced Institute of Science and Technology (JAIST)"
  echo "protocol=synapse_transfer_initialization_v1"
  echo "base_protocol=synapse_v2"
  echo "model=E2_modify_2_grouped_2d_bidirectional_sum"
  echo "condition=$CONDITION seed=$SEED epochs=300"
  echo "experiment_role=exploratory_single_seed_transfer_initialization_comparison"
  echo "job_id=$SLURM_JOB_ID node=$(hostname)"
  echo "source_commit=$(git -C "$SOURCE_REPO" rev-parse HEAD)"
  echo "trainer_sha256=$(sha256sum "$TRAINER" | awk '{print $1}')"
  echo "vmamba_sha256=$(sha256sum "$SOURCE_REPO/models/vmunet/vmamba.py" | awk '{print $1}')"
  echo "config_sha256=$(sha256sum "$SOURCE_REPO/configs/config_setting_synapse.py" | awk '{print $1}')"
  echo "imagenet_checkpoint_sha256=$(sha256sum "$IMAGENET_CKPT" | awk '{print $1}')"
  echo "fractaldb60_checkpoint_sha256=$(sha256sum "$FRACTAL_CKPT" | awk '{print $1}')"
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
  2>&1 | tee "$OUTPUT/console.log"

exit "${PIPESTATUS[0]}"
