#!/bin/bash
#SBATCH --job-name=fdb1k-extract2
#SBATCH --partition=VM-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/extract-%j.log
#SBATCH --error=/home/s2530007/BiUMamba/fractaldb1k_official_20261129/logs/extract-%j.log
# DO NOT SUBMIT without Betsy's approval. v2 (2026-11-29 JST): copy of extract_fractaldb1k.slurm; ONLY changes: job name, tarball read from data_raw/, extraction target data_extracted/.
# (v1 expects download/ and refuses if data_raw/ exists; the tarball was transferred to data_raw/.) UNTESTED on Hakusan.
# Steps: sha256 + gzip -t of the tarball, log the tar layout, extract to data_raw/, auto-detect the dir holding the 1000 class dirs,
# verify 1000 classes x 1000 images, PNG-header stats on 300 random files (size/bit-depth/colour type are RECORDED, not forced).
# Any mismatch -> exit non-zero, nothing is fixed or retried. Needs ~13 GB (tar.gz) + ~13-16 GB (extracted) on /home (Lustre, no quota).
set -euo pipefail
ROOT=/home/s2530007/BiUMamba
N="$ROOT/fractaldb1k_official_20261129"
TAR="$N/data_raw/FractalDB-1k.tar.gz"      # v2: tarball was rsync'd into data_raw/ (approved transfer), not download/
RAW="$N/data_extracted"
source "$ROOT/envs/miniforge3/etc/profile.d/conda.sh"
conda activate "$ROOT/envs/vmunet-py38"
export PYTHONDONTWRITEBYTECODE=1
[ -f "$TAR" ] || { echo "missing $TAR"; exit 74; }
[ ! -e "$RAW" ] || { echo "$RAW already exists"; exit 73; }
mkdir -p "$N/records"
ls -l "$TAR"; sha256sum "$TAR" | tee "$N/records/FractalDB-1k.tar.gz.sha256"
gzip -t "$TAR" && echo "gzip test OK"
{ tar -tzf "$TAR" | head -30; } > "$N/records/tar_layout_head.txt" 2>/dev/null || true
cat "$N/records/tar_layout_head.txt"
mkdir -p "$RAW"
tar -xzf "$TAR" -C "$RAW"
python - <<'PY'
import os, random, struct, json, collections
from pathlib import Path
raw = Path("/home/s2530007/BiUMamba/fractaldb1k_official_20261129/data_extracted")
cands = []
for depth_root in [raw] + [p for p in raw.iterdir() if p.is_dir()] + [q for p in raw.iterdir() if p.is_dir() for q in p.iterdir() if q.is_dir()][:50]:
    subs = [p for p in depth_root.iterdir() if p.is_dir()]
    if len(subs) == 1000:
        cands.append(depth_root)
assert len(cands) == 1, f"class-root candidates: {cands}"
root = cands[0]
print("CLASS ROOT:", root)
(raw.parent / "records" / "RAW_ROOT.txt").write_text(str(root) + "\n")
classes = sorted(p for p in root.iterdir() if p.is_dir())
bad, total = [], 0
for c in classes:
    k = sum(1 for f in c.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    total += k
    if k != 1000:
        bad.append((c.name, k))
print("classes", len(classes), "images", total, "bad", bad[:10])
assert len(classes) == 1000 and total == 1_000_000 and not bad, "count mismatch (see above); nothing was modified"
files = [f for c in classes for f in c.iterdir()]
random.Random(0).shuffle(files)
stats = collections.Counter()
for p in files[:300]:
    h = p.open("rb").read(33)
    if h[:8] == b"\x89PNG\r\n\x1a\n":
        w, hh, bd, ct = struct.unpack(">IIBB", h[16:26]); stats[("png", w, hh, bd, ct)] += 1
    else:
        stats[("not-png", p.suffix)] += 1
print("header stats (kind,w,h,bitdepth,colortype):", dict(stats))
(raw.parent / "records" / "official_png_header_stats.json").write_text(json.dumps([[list(k), v] for k, v in stats.items()], indent=2))
print("names sample:", [f.name for f in sorted(classes[0].iterdir())[:6]])
PY
du -sh --apparent-size "$RAW" || true
echo "done $(date -Is)"
