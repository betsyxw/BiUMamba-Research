#!/bin/bash
#SBATCH --job-name=fdb1k-B-sub300-resume
#SBATCH --partition=GPU-1A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --time=08:00:00
#SBATCH --dependency=afterany:1185067
#SBATCH --output=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/pretrain-%x-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/pretrain-%x-%j.log
# NEW file 2026-12-06 (approved by Betsy 12/6 21:20 JST). RESUME segment 1 for job 1185067 (FractalDB-1k, VERSION B: 1000 classes x 300 images, 90 epochs).
# The original script pretrain_fractaldb1k_B_sub300_v2.slurm is NOT modified. This file runs the SAME trainer command with the SAME arguments
# (pretrain_fractaldb1k_resume.py, epochs 90, batch 64, workers 8, seed 42, per-class 300, select-seed 42) in the SAME work dir of job 1185067,
# which continues from pretrain/latest_resume.pth (exact per-epoch resume by design of the trainer; cosine T_max stays 90).
# Differences vs the original: (a) guard: latest_resume.pth must load + have a valid epoch + matching config, else exit non-zero (never start from scratch);
# (b) cp -n backup of latest_resume.pth / latest_resume.prev.pth / pretraining_history.json / run_config.json before training; (c) --time-budget-sec 27000 (clean stop under 8 h).
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/fractaldb1k_official_20261129"
REPO="$ROOT/repos/ACDC_fractaldb60_25pct_exec"
SCRIPT="$N/pretrain_fractaldb1k_resume.py"
EPOCHS=90
TAG=B_sub300_${EPOCHS}ep
PER_CLASS=300
DATA="$N/data256/full"
FIRST_JOB=1185067
OUT="$N/runs/pretrain_${TAG}_seed42_job${FIRST_JOB}"
[ -d "$OUT" ] && [ -d "$OUT/pretrain" ] || { echo "run dir missing: $OUT"; exit 74; }
# the first job must be finished (dependency should guarantee it); refuse to run beside it
if st=$(squeue -h -j "$FIRST_JOB" -o %T 2>/dev/null) && [ -n "$st" ]; then echo "job $FIRST_JOB still in squeue ($st); refusing to run concurrently"; exit 75; fi
nc=$(find "$DATA" -mindepth 1 -maxdepth 1 -type d | wc -l)
[ "$nc" -eq 1000 ] || { echo "Expected 1000 class dirs in $DATA, found $nc"; exit 71; }
SEG=$(find "$OUT" -maxdepth 1 -name "STARTED_UTC_seg*.txt" | wc -l)
finish() { code=$?; trap - EXIT; echo "$code" > "$OUT/EXIT_CODE_seg${SEG}_job${SLURM_JOB_ID}.txt"; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/FINISHED_UTC_seg${SEG}.txt"; sync; exit "$code"; }
trap finish EXIT
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1
# ---- GUARD: resume checkpoint must be readable; never fall back to a fresh start ----
export OUT EPOCHS
python - <<'PY'
import json, os, sys, torch
out = os.environ["OUT"]; epochs = int(os.environ["EPOCHS"]); p = os.path.join(out, "pretrain", "latest_resume.pth")
if not os.path.isfile(p): sys.exit(f"GUARD FAIL: missing {p}")
try:
    ck = torch.load(p, map_location="cpu", weights_only=False)
except TypeError:
    ck = torch.load(p, map_location="cpu")
except Exception as e:
    sys.exit(f"GUARD FAIL: cannot load {p}: {str(e)[:200]}")
for k in ("model_full", "optimizer", "scheduler", "epoch", "history", "config", "rng"):
    if k not in ck: sys.exit(f"GUARD FAIL: key {k} missing in {p}")
e = ck["epoch"]
if not isinstance(e, int) or not (1 <= e <= epochs): sys.exit(f"GUARD FAIL: bad epoch {e!r}")
if len(ck["history"]) != e or ck["history"][-1]["epoch"] != e: sys.exit(f"GUARD FAIL: history length {len(ck['history'])} != epoch {e}")
rc = json.load(open(os.path.join(out, "pretrain", "run_config.json")))
if ck["config"] != rc: sys.exit(f"GUARD FAIL: checkpoint config != run_config.json\n{ck['config']}\n{rc}")
if rc["epochs"] != epochs: sys.exit("GUARD FAIL: epochs mismatch")
print(f"GUARD OK: {p} epoch={e}/{epochs}; trainer will resume at epoch {e+1}; last loss={ck['history'][-1]['loss']:.4f} acc={ck['history'][-1]['accuracy']:.4f}", flush=True)
PY
# ---- backup of the seg0 end state (cp -n, never overwrite) ----
BK="$OUT/backup_before_seg${SEG}_job${SLURM_JOB_ID}_$(date +%Y%m%dT%H%M%S)"
mkdir "$BK"
for f in latest_resume.pth latest_resume.prev.pth pretraining_history.json run_config.json; do
  [ -e "$OUT/pretrain/$f" ] && cp -n -p "$OUT/pretrain/$f" "$BK/$f"
done
sha256sum "$BK"/* > "$BK/SHA256SUMS.txt"
echo "backup: $BK"; ls -la "$BK"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/STARTED_UTC_seg${SEG}.txt"
{ echo "tag=$TAG"; echo "epochs=$EPOCHS"; echo "per_class=$PER_CLASS"; echo "segment=$SEG job=$SLURM_JOB_ID first_job=$FIRST_JOB (resume script pretrain_fractaldb1k_B_sub300_resume_seg1_20261206.slurm)"; echo "node=$(hostname)"
  echo "script_sha256=$(sha256sum $SCRIPT | awk '{print $1}')"; echo "classes=$nc"; } >> "$OUT/run_manifest.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/gpu_info.txt"
cd "$REPO"   # needs models.vmunet on sys.path (script uses cwd)
CUDA_VISIBLE_DEVICES=0 python -u "$SCRIPT" --data-root "$DATA" --work-dir "$OUT/pretrain" --epochs "$EPOCHS" --batch-size 64 --num-workers 8 --seed 42 \
  --num-classes 1000 --expect-per-class 1000 --per-class "$PER_CLASS" --select-seed 42 --time-budget-sec 27000 2>&1 | tee -a "$OUT/console.log"
