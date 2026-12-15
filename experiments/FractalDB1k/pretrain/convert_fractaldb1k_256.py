#!/usr/bin/env python3
"""Official FractalDB-1k (class dirs of PNG, nominally 1000 x 1000, 362x362 patch_gray) -> 256x256 8-bit grayscale PNG.
Why: the FDB-60 / FDB-100 data used in our runs are 256x256 'L' PNG rendered natively at 256 px by make_us_fractaldb.py (no resizing step).
Official data are rendered at another size (362 per exe.sh), so we resize once, offline, so the pretrain pipeline sees the same input size.
Method: convert('L') -> if square: resize((256,256), LANCZOS) [no crop, whole fractal kept]; else resize short side to 256 + center crop.
        (PIL LANCZOS = anti-aliased; same filter family as the ImageNet-100 control script.) Intensities are NOT normalised.
Output: <out>/<class>/<original_stem>.png  (same names -> subset rule identical to pretrain_fractaldb1k_resume.py)
Subset (optional): --per-class N --select sample : sorted(random.Random(f"{seed}:{class}").sample(range(n_class), N))  [default, seed 42]
                   --select first               : first N by sorted file name (WARNING: official names start with the weight index, so 'first N'
                                                   covers only the first weight settings -> biased; not recommended).
Deterministic (no RNG in the conversion), shardable (class index % n == i), refuses to touch existing class dirs, no network access.
Manifest: <out>/manifests/manifest_shardIofN.csv (class, out_name, src_rel, src_w, src_h, src_mode)."""
import argparse, csv, json, random
from pathlib import Path
from PIL import Image

EXT = {".png", ".jpg", ".jpeg"}


def to_gray_size(im, size):
    im = im.convert("L")
    w, h = im.size
    if w == h:
        return im if w == size else im.resize((size, size), Image.LANCZOS)
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    l, t = (nw - size) // 2, (nh - size) // 2
    return im.crop((l, t, l + size, t + size))


def choose(files, cname, per_class, select, seed):
    if not per_class:
        return files
    if per_class > len(files):
        raise SystemExit(f"{cname}: only {len(files)} files, need {per_class}")
    if select == "first":
        return files[:per_class]
    pick = sorted(random.Random(f"{seed}:{cname}").sample(range(len(files)), per_class))
    return [files[j] for j in pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="dir containing the class dirs (autodetected root of the extracted tar)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--select", choices=["sample", "first"], default="sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--expect-classes", type=int, default=1000)
    ap.add_argument("--expect-per-class", type=int, default=1000)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-classes", type=int, default=0, help="testing only: use first K classes")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    classes = sorted(p.name for p in a.src.iterdir() if p.is_dir())
    if len(classes) != a.expect_classes and not a.max_classes:
        raise SystemExit(f"expected {a.expect_classes} class dirs in {a.src}, found {len(classes)}")
    if a.max_classes:
        classes = classes[: a.max_classes]
    (a.out / "manifests").mkdir(parents=True, exist_ok=True)
    rows = []
    for ci, cname in enumerate(classes):
        if ci % sn != si:
            continue
        files = sorted(p for p in (a.src / cname).iterdir() if p.suffix.lower() in EXT)
        if not a.max_classes and len(files) != a.expect_per_class:
            raise SystemExit(f"{cname}: {len(files)} images, expected {a.expect_per_class}")
        d = a.out / cname
        d.mkdir(parents=True, exist_ok=False)
        for f in choose(files, cname, a.per_class, a.select, a.seed):
            with Image.open(f) as im:
                w, h, mode = im.size[0], im.size[1], im.mode
                to_gray_size(im, a.size).save(d / (f.stem + ".png"))
            rows.append((cname, f.stem + ".png", f"{cname}/{f.name}", w, h, mode))
    with open(a.out / "manifests" / f"manifest_shard{si}of{sn}.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["class", "out_name", "src_rel", "src_w", "src_h", "src_mode"]); wr.writerows(rows)
    (a.out / "manifests" / f"meta_shard{si}of{sn}.json").write_text(json.dumps({**vars(a), "n_images": len(rows)}, default=str, indent=2))
    print("shard", a.shard, "images", len(rows))


if __name__ == "__main__":
    main()
