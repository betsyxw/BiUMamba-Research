#!/usr/bin/env python3
import json, hashlib, csv, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
HB = "/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/malignant/"
HF = "/home/s2530007/BiUMamba/fractaldb1k_official_20261129/data_extracted/FractalDB-1k/"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
hk = {}  # Hakusan-side sha256 (computed on Hakusan with sha256sum)
for l in open(ROOT/"hakusan_evidence/busi_hakusan_sha.txt"):
    h, p = l.rstrip("\n").split("  ", 1); hk[p] = h
for l in open(ROOT/"hakusan_evidence/fd_hakusan_sha.txt"):
    h, p = l.rstrip("\n").split("  ", 1); hk[p] = h
man = {r["sample_id"]: r for r in csv.DictReader(open(ROOT/"hakusan_evidence/proto/clean_manifest.csv"))}
busi = []
for c in json.load(open(ROOT/"busi/busi_candidates.json")):
    m = man[c["case_id"]]; assert m["class_name"] == "malignant" and m["split"] == "train"
    ent = dict(label=c["label"], case_id=c["case_id"], group_id=m["group_id"], split=m["split"], class_name="malignant", note=c["note"], duplicate_count=int(m["duplicate_count"]), files=[])
    for kind, fn, msha in [("image", c["image_file"], m["image_sha256"]), ("mask", c["mask_file"], m["mask_sha256"])]:
        hp = HB + fn; local = sha(ROOT/"busi/originals"/fn)
        ent["files"].append(dict(kind=kind, file=fn, hakusan_path=hp, sha256_hakusan=hk[hp], sha256_box_copy=local, sha256_in_clean_manifest=msha,
            match_hakusan_vs_copy=hk[hp] == local, match_manifest=msha == local))
    busi.append(ent)
sel = json.load(open(ROOT/"fractal/selected_files.json")); fr = []
for c in json.load(open(ROOT/"fractal/fractal_candidates.json")):
    ent = dict(label=c["label"], class_id=c["class_id"], note=c["note"], files=[])
    for fn in sel[c["class_id"]]:
        hp = HF + c["class_id"] + "/" + fn; local = sha(ROOT/"fractal/originals"/c["class_id"]/fn)
        ent["files"].append(dict(file=fn, hakusan_path=hp, hakusan_256px_copy=hp.replace("data_extracted/FractalDB-1k", "data256/full"), sha256_hakusan=hk[hp], sha256_box_copy=local, match=hk[hp] == local))
    fr.append(ent)
rec = dict(
 title="Figure 2.3 candidate sheets - source record (candidates only; final figure not made)",
 created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
 access_rules="Hakusan read-only via the Mac ssh (cat / tar streaming / sha256sum / sed / grep / ls / find only). No sbatch/scancel/scontrol, no GPU job, nothing written on Hakusan. Overleaf untouched.",
 busi=dict(
  dataset="BUSI (Breast Ultrasound Images with ground truth), Hakusan copy /home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT (malignant folder)",
  protocol="busi_v1_clean (frozen manifest + stratified image-group split, split_seed 42; 529 kept groups of 587; train 371 / val 53 / test 105; malignant train 113)",
  split_evidence=dict(
   split_file_used="/home/s2530007/BiUMamba/repos/BUSI_v1_clean_exec/research/protocols/busi_v1_clean/clean_manifest.csv (column split) and splits/train_groups.txt",
   builder="build_busi_v1_clean_protocol.py (assign_stratified_split, seed 42; per class 10 percent validation, 20 percent test, rest train)",
   trainer_reads="experiments/BUSI_v1_clean/train_busi_v1_clean.py hashes and reads clean_manifest.csv + splits/{train,validation,test}_groups.txt; the training run slurm (busi_e2_a100_matched_20261129) uses --protocol-dir busi_v1_clean and states 'Train+val only: the test set is never constructed'",
   copies_identical="clean_manifest.csv and the 3 split lists are byte-identical in all 7 protocol copies found under /home/s2530007/BiUMamba (sha256 checked)",
   sha256={"clean_manifest.csv":"33c4b57e8c48c86ba8ec9efdc5ee88cea07d6d6fa27c2c3bba8b3a1aa45fdd44","splits/train_groups.txt":"bcd469e897e735c9abbb0643d9a4b1ef7bfc4d5752015ffe6c472bb440cb6eba","splits/validation_groups.txt":"c8e7a2e1a026ef3129c69b04ff308a67773973d4c70efc4c182b2c012ca36fb9","splits/test_groups.txt":"59d938e73ed8e020c2e88e1e7412153203b63cac7d3ec659d14c730a1d8883dc"},
   consistency_check="manifest split column agrees with train_groups.txt for all 529 groups; train/validation/test lists are disjoint (371+53+105)",
   test_access="NO test-set image or mask was read, listed, copied or viewed. Only the 113 training-split malignant groups were fetched: exactly the 226 files (image + mask) in hakusan_evidence/busi_train_malignant_list.txt, built from clean_manifest.csv rows with class_name=malignant and split=train. The dataset folder was never listed; test membership was only ever seen as group IDs in split-list files / manifest rows.",
   note="The manifest and split lists (names only) were read on Hakusan; they include test group IDs and file names but no test pixel data was opened."),
  selection=dict(shortlist="GT-mask shape metrics on the 113 training malignant masks (solidity, perimeter^2/(4 pi A), convexity-defect count/depth; scripts/busi_shape_metrics.py), top 54 viewed in screening sheets (busi/screen_*.png), 14 chosen by eye (irregular, lobulated, spiculated/angular, branching outlines, heterogeneous texture). No model predictions or per-case scores used.",
   edits="none: originals and masks copied byte-for-byte; the yellow contour exists only in the sheet's third panel next to the unmodified original"),
  candidates=busi),
 fractaldb=dict(
  dataset="FractalDB-1k official archive (Hakusan copy), B_sub300 subset only (1,000 classes x 300 images, select_seed 42)",
  subset_rule="sorted(random.Random(f'42:{class_name}').sample(range(n_class), 300)) over the path-sorted class file list = select_per_class() in /home/s2530007/BiUMamba/fractaldb1k_official_20261129/pretrain_fractaldb1k_resume.py (used by pre-training runs pretrain_B_sub300_90ep_seed42_job1168421 / job1185067); membership list recomputed (fractal/screen/sel_all.json) and every shown file verified as a member",
  not_used="FractalDB-10K and non-subset images",
  screening="one B_sub300 image (weight 00, flip0) of 970 of the 1,000 classes (30 classes have no such member) screened with simple metrics (ink fraction, closed-mask solidity, perimeter^2/area, radial spread: scripts/fractal_screen_metrics.py; the metric ranking favoured thin needle-like fractals, so the final 14 were picked by eye from contact sheets for dense, irregular, spiculated/radial/branching appearance)",
  sample_rule="per class up to 3 files of the class's B_sub300 members with weight index 00 and flip0 (same class folder), highest ink fraction, shown in count order; classes with fewer members show 1-2 images",
  display="display only: linear window 0-127 -> black-white (stored dot value 127); files unmodified",
  candidates=fr))
ok = all(f["match_hakusan_vs_copy"] and f["match_manifest"] for e in busi for f in e["files"]) and all(f["match"] for e in fr for f in e["files"])
rec["sha256_verification"] = dict(all_match=ok, busi_files=sum(len(e["files"]) for e in busi), fractal_files=sum(len(e["files"]) for e in fr),
  method="sha256sum run on Hakusan over the exact paths; compared with sha256 of the copy on the box (and for BUSI with image_sha256/mask_sha256 in clean_manifest.csv); the Mac copy is verified separately after copying")
json.dump(rec, open(ROOT/"fig2_3_candidates_source_record.json", "w"), indent=1, ensure_ascii=False)
print("all_match", ok, rec["sha256_verification"])
