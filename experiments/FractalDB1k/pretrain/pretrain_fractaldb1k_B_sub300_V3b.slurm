#!/bin/bash
#SBATCH --job-name=fdb1k-V3b
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/pretrain-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/pretrain-%x-%j.log
# V3b 2026-12-05 JST (Betsy t119u, card 21:04): copy of pretrain_fractaldb1k_B_sub300_V3.slurm. Only changes: job name fdb1k-V3b, SCRIPT=pretrain_fractaldb1k_resume_v1v3b.py (V3 constants 0.10/0.14 = script defaults), TAG ..._V3b. Submit once, no retry.
# Same as the FDB-100 launcher (pretrain_100c_300ep.slurm): 1 A100, 8 CPU, 64G, encoder [2,2,2,2] original SS2D, batch 64, fp32, AdamW, cosine, seed 42,
# 8 workers, RandomResizedCrop(0.7-1)+flip. Differences: script pretrain_fractaldb1k_resume.py (per-epoch resumable), 1000 classes, data = official
# FractalDB-1k converted to 256 px gray, --time 72 h = the Betsy cap (pessimistic estimate stays below it, see README_PLAN.md).
# FIRST segment:  sbatch <this file>                      -> work dir runs/..._job<THIS JOB ID>
# RESUME segment: sbatch --export=ALL,RESUME_JOB=<first job id> <this file>   (same command, continues at the next epoch; no-op if already finished)
# The script stops cleanly (exit 0, INCOMPLETE_NEEDS_RESUME.txt) when the next epoch would not fit in the 71 h budget.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/fractaldb1k_official_20261129"
REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
SCRIPT="$N/pretrain_fractaldb1k_resume_v1v3b.py"
VARIANT=V3
EPOCHS=${EPOCHS:-90}
TAG=B_sub300_${EPOCHS}ep_V3b
PER_CLASS=300
DATA="$N/data256/full"
FIRST_JOB=${RESUME_JOB:-$SLURM_JOB_ID}
OUT="$N/runs/pretrain_${TAG}_seed42_job${FIRST_JOB}"
if [ -n "${RESUME_JOB:-}" ]; then [ -d "$OUT" ] || { echo "RESUME_JOB dir missing: $OUT"; exit 74; }; else [ ! -e "$OUT" ] || { echo "Refusing to reuse $OUT"; exit 73; }; fi
nc=$(find "$DATA" -mindepth 1 -maxdepth 1 -type d | wc -l)
[ "$nc" -eq 1000 ] || { echo "Expected 1000 class dirs in $DATA, found $nc (full image count is checked by the script)"; exit 71; }
mkdir -p "$OUT"
SEG=$(find "$OUT" -maxdepth 1 -name "STARTED_UTC_seg*.txt" | wc -l)   # FIX 2026-12-03 (t110u): ls returned 2 on first run, pipefail+set -e killed job 1168421
finish() { code=$?; trap - EXIT; echo "$code" > "$OUT/EXIT_CODE_seg${SEG}_job${SLURM_JOB_ID}.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/FINISHED_UTC_seg${SEG}.txt"; sync; exit "$code"; }
trap finish EXIT
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/STARTED_UTC_seg${SEG}.txt"
{ echo "tag=$TAG"; echo "epochs=$EPOCHS"; echo "per_class=$PER_CLASS"; echo "segment=$SEG job=$SLURM_JOB_ID first_job=$FIRST_JOB"; echo "node=$(hostname)"
  echo "script_sha256=$(sha256sum $SCRIPT | awk '{print $1}')"; echo "classes=$nc"; } >> "$OUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/gpu_info.txt"
cd "$REPO"   # needs models.vmunet on sys.path (script uses cwd)
CUDA_VISIBLE_DEVICES=0 python -u "$SCRIPT" --data-root "$DATA" --work-dir "$OUT/pretrain" --epochs "$EPOCHS" --batch-size 64 --num-workers 8 --seed 42 \
  --num-classes 1000 --expect-per-class 1000 --per-class "$PER_CLASS" --select-seed 42 --time-budget-sec 255600 --variant "$VARIANT" 2>&1 | tee -a "$OUT/console.log"
