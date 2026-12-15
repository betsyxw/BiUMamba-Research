#!/bin/bash
#SBATCH --job-name=acdc-fdb25
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/s2530007/BiUMamba/logs/acdc_fdb25-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/logs/acdc_fdb25-%j.log

set -euo pipefail

ROOT=/home/s2530007/BiUMamba
REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
PYTHON="$ROOT/envs/vmunet-py38/bin/python"
DATA="$ROOT/datasets/ACDC_hf_preprocessed_train100"
PRETRAIN="$ROOT/checkpoints/fractaldb60_vmamba_encoder_epoch90.pth"
IMAGENET="$REPO/pre_trained_weights/vmamba_small_e238_ema.pth"
PROTOCOL="$REPO/research/protocols/acdc_fractaldb60_pilot_v1"
RUN_ROOT="$ROOT/runs/acdc_fractaldb60_25pct_additional_seeds_hakusan"

test -x "$PYTHON"
test -d "$DATA"
test -d "$REPO"
test -f "$IMAGENET"
test -f "$PRETRAIN"

mkdir -p "$ROOT/logs" "$RUN_ROOT"
cd "$REPO"

for seed in 3407 2026; do
  for condition in scratch imagenet fractaldb60; do
    output="$RUN_ROOT/seed${seed}_${condition}"
    if [[ -f "$output/COMPLETED_UTC.txt" ]]; then
      echo "Already complete, verifying and skipping: $output"
      test -f "$output/checkpoints/best_validation.pth"
      test "$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$output/training_summary.json")" = 300
      continue
    fi
    if [[ -e "$output" ]]; then
      echo "Incomplete output already exists; refusing to overwrite: $output"
      exit 73
    fi

    args=(
      --condition "$condition"
      --epochs 300
      --label-fraction 25
      --seed "$seed"
      --work-dir "$output"
      --data-root "$DATA"
      --protocol-dir "$PROTOCOL"
    )

    if [[ "$condition" == imagenet ]]; then
      args+=(--imagenet-checkpoint "$IMAGENET")
    elif [[ "$condition" == fractaldb60 ]]; then
      args+=(--fractaldb60-checkpoint "$PRETRAIN")
    fi

    {
      echo "job_id=$SLURM_JOB_ID"
      echo "node=$(hostname)"
      echo "condition=$condition"
      echo "seed=$seed"
      echo "source_commit=$(git rev-parse HEAD 2>/dev/null || true)"
      echo "fractaldb60_checkpoint_sha256=$(sha256sum "$PRETRAIN" | awk '{print $1}')"
    } > "$output.manifest.txt"

    "$PYTHON" "$PROTOCOL/train_acdc25.py" "${args[@]}"

    test -f "$output/checkpoints/best_validation.pth"
    test -f "$output/training_summary.json"
    test "$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$output/training_summary.json")" = 300
    sha256sum \
      "$output/checkpoints/best_validation.pth" \
      "$output/training_summary.json" \
      "$output/validation_history.json" \
      > "$output/SHA256SUMS.txt"
    date -u +%FT%TZ > "$output/COMPLETED_UTC.txt"
  done
done

date -u +%FT%TZ > "$RUN_ROOT/ALL_ADDITIONAL_SEEDS_COMPLETED_UTC.txt"
