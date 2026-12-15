#!/bin/bash
# NOT SUBMITTED.  Companion to profile_scan_models.py (written 2026-11-27).
# Submit later with:  sbatch /home/s2530007/BiUMamba/profiling_20261127/run_profile_a100.slurm
#SBATCH --job-name=biu-profile
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/s2530007/BiUMamba/profiling_20261127/logs/profile-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/profiling_20261127/logs/profile-%x-%j.log
set -euo pipefail

ROOT=/home/s2530007/BiUMamba
PROFDIR="$ROOT/profiling_20261127"
SOURCE="$ROOT/repos/phase2_scan_budget_frozen_20261125"   # frozen tree: read-only, only copied
[ -n "${JOBDIR:-}" ] && [ -d "$JOBDIR" ] || { echo "JOBDIR unavailable"; exit 70; }

source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"

cp -a "$SOURCE" "$JOBDIR/repo"      # job-local copy, same pattern as phase2_train.slurm
cd "$JOBDIR/repo"

echo "job_id=$SLURM_JOB_ID node=$(hostname) start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "base_commit=$(git -C "$SOURCE" rev-parse HEAD)"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
python -c "import torch,mamba_ssm;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"

# Default: fp32 + AMP, 50 warm-up + 200 timed iterations, 10 profiled forwards, training-step memory
# (bs 32), plus the E1-Narrow width-reduced baseline.  Remove --include-narrow / --train-memory to shorten.
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 python "$PROFDIR/profile_scan_models.py" \
  --repo "$JOBDIR/repo" \
  --out-root "$PROFDIR" \
  --precisions fp32,amp \
  --warmup 50 --iters 200 --prof-iters 10 \
  --train-memory --train-batch 32 --train-iters 5 \
  --include-narrow
echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
