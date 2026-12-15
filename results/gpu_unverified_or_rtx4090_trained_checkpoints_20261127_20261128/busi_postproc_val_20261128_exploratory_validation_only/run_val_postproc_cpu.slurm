#!/bin/bash
#SBATCH --job-name=busi-ppval-cpu
#SBATCH --partition=VM-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/home/s2530007/BiUMamba/busi_postproc_val_20261128/records/slurm-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/busi_postproc_val_20261128/records/slurm-%j.log
# Created 2026-11-28 (JST) for xuwen. CPU ONLY (no --gres). BUSI v1_clean VALIDATION split only; no test data.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/busi_postproc_val_20261128"
OUT="$N/results_job${SLURM_JOB_ID}"
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
echo "node=$(hostname) start=$(date -Is)"; nproc
cd "$N/repo"
python ../infer_val_postproc.py --out "$OUT" --batch 8 --threads 16
echo "end=$(date -Is)"
