#!/bin/bash
#SBATCH --job-name=fdb1k-conv256
#SBATCH --partition=VM-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/conv256-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/conv256-%j.log
# DO NOT SUBMIT without Betsy's approval (prepared 2026-11-29 JST, UNTESTED on Hakusan). Run after extract_fractaldb1k.slurm succeeded.
# ONE 8-CPU job, 8 parallel shards (VM-CPU QOS MaxJobsPU=1). Full 1M images -> data256/full (1000 classes x 1000, 256x256 'L' PNG).
# Optional subset conversion: sbatch --export=ALL,PER_CLASS=300 ...  -> data256/sub300 (seeded sample, seed 42; same rule as the pretrain-time subset).
# Estimate (unmeasured): ~10-20 ms/image/core -> 1M images ~25-45 min on 8 cores.
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/fractaldb1k_official_20261129"
PER_CLASS=${PER_CLASS:-0}
SUB=full; [ "$PER_CLASS" -eq 0 ] || SUB="sub${PER_CLASS}"
OUTD="$N/data256/$SUB"
SRC=$(cat "$N/records/RAW_ROOT.txt")
[ -d "$SRC" ] || { echo "missing source root $SRC (run extract first)"; exit 74; }
[ ! -e "$OUTD" ] || { echo "$OUTD already exists"; exit 73; }
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUTD"
pids=()
for s in 0 1 2 3 4 5 6 7; do
  python "$N/convert_fractaldb1k_256.py" --src "$SRC" --out "$OUTD/.stage" --per-class "$PER_CLASS" --select sample --seed 42 --size 256 --shard ${s}/8 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" -eq 0 ] || { echo "a shard failed"; exit 75; }
# the converter writes <out>/<class>/ and <out>/manifests; move manifests out of the ImageFolder root
mkdir -p "$N/records/manifests_$SUB"; mv "$OUTD/.stage/manifests"/* "$N/records/manifests_$SUB/"; rmdir "$OUTD/.stage/manifests"
for c in "$OUTD/.stage"/*; do mv "$c" "$OUTD/"; done; rmdir "$OUTD/.stage"
want=1000; [ "$PER_CLASS" -eq 0 ] || want=$PER_CLASS
nc=$(find "$OUTD" -mindepth 1 -maxdepth 1 -type d | wc -l); np=$(find "$OUTD" -mindepth 2 -maxdepth 2 -type f -name '*.png' | wc -l)
echo "classes=$nc png=$np (want 1000 / $((1000*want)))"
[ "$nc" -eq 1000 ] && [ "$np" -eq $((1000*want)) ] || { echo "count mismatch"; exit 76; }
bad=$(for c in "$OUTD"/*; do k=$(find "$c" -type f -name '*.png' | wc -l); [ "$k" -eq "$want" ] || echo "$(basename $c)=$k"; done)
[ -z "$bad" ] || { echo "classes not $want: $bad"; exit 77; }
python - <<PY
import struct, random
from pathlib import Path
files = sorted(Path("$OUTD").glob("*/*.png")); random.Random(0).shuffle(files)
for p in files[:300]:
    h = p.open("rb").read(33); assert h[:8] == b"\x89PNG\r\n\x1a\n"
    w, hh, bd, ct = struct.unpack(">IIBB", h[16:26]); assert (w, hh, bd, ct) == (256, 256, 8, 0), (p, w, hh, bd, ct)
print("header check OK on 300 random files (256x256, 8-bit, grayscale)")
PY
du -sh --apparent-size "$OUTD" || true
echo "done $(date -Is)"
