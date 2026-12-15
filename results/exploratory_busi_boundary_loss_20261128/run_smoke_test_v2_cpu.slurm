#!/bin/bash
#SBATCH --job-name=busi-bl-smoke-v2
#SBATCH --partition=VM-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/s2530007/BiUMamba/busi_boundary_loss_20261128/records/slurm-smoke-v2-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/busi_boundary_loss_20261128/records/slurm-smoke-v2-%j.log
# Created 2026-11-28 (JST) for xuwen. CPU ONLY (no --gres). Boundary-loss smoke test v2.
# NEW FILE. Does not modify smoke_test_boundary_loss_cpu.py or any existing file.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
BL="$ROOT/busi_boundary_loss_20261128"
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
echo "node=$(hostname) start=$(date -Is) job=$SLURM_JOB_ID"
nproc
cd "$BL/repo"
python -u "$BL/smoke_test_boundary_loss_cpu_v2.py"
echo "end=$(date -Is) exit=${PIPESTATUS[0]:-0}"
