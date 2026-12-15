#!/usr/bin/env python3
import json, datetime, hashlib
from pathlib import Path
O = Path(__file__).resolve().parent
lay = json.load(open(O/"_layout_record.json"))
HF = "/home/s2530007/BiUMamba/fractaldb1k_official_20261129/data_extracted/FractalDB-1k/"
HB = "/home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/malignant/"
hk_fr = {"00255_00_count_0_flip0.png": "f7056d86e441a8cd0cae172198e27e7b65e6ce59a55bd1bc7fccb4574ff25a18",
         "00253_00_count_1_flip0.png": "1d241613a2692a9bc2664bb077bd432465e7c6375ac76475f7d97d3fa637f894",
         "00912_00_count_4_flip0.png": "8fd21157887175582675b91c7c13b2e9a435c9617c9c2a1e5ed22794a46320e6"}
hk_bu = {"malignant (179).png": "1710726133e5ecdd310e6cd9acf9c59bb4bbd1d0aa7cbd5e2f4275be9bcb7abd",
         "malignant (179)_mask.png": "3a4206216bf2ec391280f4c61c54eda9916df62edce9d431d38e58ef8c2bbecf",
         "malignant (16).png": "daadc9f5904895a217f1474daade2c4522d62d3de45683d460c07a0c5fb6015c",
         "malignant (16)_mask.png": "a0a3c64e64c55e9a6e7757a689eafd3671aa8310db268d6285e7afbdb4fc9ae3",
         "malignant (59).png": "9199b3a650d45fe2c6ff35d020252284c9730a65dbdcdd5d24284fc2ab0092f6",
         "malignant (59)_mask.png": "9b5a14016656a7b703d2b020e171795d829767afc1c049eb55dd6aa3830d52c4"}
groups = {"malignant (179)": "group_0465", "malignant (16)": "group_0330", "malignant (59)": "group_0369"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = []
allok = True
for rr in lay["rows"]:
    f = rr["fractal"]; b = rr["busi"]
    fn = Path(f["file"]).name; fsha = sha(O/"data_fig2_3_v1"/f["file"])
    fent = dict(candidate=f["candidate"], class_id=f["class_id"], file=fn, hakusan_path=HF + f["class_id"] + "/" + fn,
                box_copy="data_fig2_3_v1/" + f["file"], sha256_hakusan=hk_fr[fn], sha256_box_copy=fsha, match=hk_fr[fn] == fsha,
                b_sub300_member=True, size_px=f["size_px"], crop=f["crop"], display=f["display"])
    bi = Path(b["image"]).name; bm = Path(b["mask"]).name
    si = sha(O/"data_fig2_3_v1"/b["image"]); sm = sha(O/"data_fig2_3_v1"/b["mask"])
    bent = dict(candidate=b["candidate"], case_id=b["case_id"], group_id=groups[b["case_id"]], split="train", class_name="malignant",
                image=dict(file=bi, hakusan_path=HB + bi, box_copy="data_fig2_3_v1/" + b["image"], sha256_hakusan=hk_bu[bi], sha256_box_copy=si, match=hk_bu[bi] == si),
                mask=dict(file=bm, hakusan_path=HB + bm, box_copy="data_fig2_3_v1/" + b["mask"], sha256_hakusan=hk_bu[bm], sha256_box_copy=sm, match=hk_bu[bm] == sm),
                image_size_wh=b["image_size_wh"], crop_xyxy_exclusive=b["crop_xyxy_exclusive"], crop_details=b["crop_rule"], same_crop_for_b_and_c=True)
    allok &= fent["match"] and bent["image"]["match"] and bent["mask"]["match"]
    rows.append(dict(row=rr["row"], fractal=fent, busi=bent))
rec = dict(
 title="Fig 2.3 v1 - FractalDB-1k vs BUSI malignant comparison - source record",
 created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
 selection="Pairs chosen by Betsy from the candidate sheets in /workspace/figures/fig2_3_candidates_20261214/ (busi_malignant_candidates, fractaldb_b_sub300_candidates).",
 layout="3 rows x 3 columns; titles (a) FractalDB-1k, (b) BUSI Ultrasound, (c) Ground Truth Overlay; row labels give the real FractalDB class ID and BUSI case ID; no figure number or caption in the image; pure white background; DejaVu Sans, pdf.fonttype 42, title style as Figure 1.4 (bold, navy #16334c).",
 figure_size_in=lay["figure_size_in"], panel_side_in=lay["panel_side_in"],
 rows=rows,
 fractaldb=dict(dataset="FractalDB-1k official archive, B_sub300 subset (1,000 classes x 300, select_seed 42)",
   membership="checked against the recomputed B_sub300 list (select_per_class rule: sorted(random.Random('42:<class>').sample(range(n), 300)) over the path-sorted class file list): 00255_00_count_0_flip0, 00253_00_count_1_flip0 and 00912_00_count_4_flip0 are all members. The requested names 00255_00_count_0 and 00912_00_count_4 are the flip0 files, as shown on the candidate sheet.",
   files_already_copied="all three requested files were already among the read-only copies made for the candidate sheets; SHA256 re-computed on Hakusan now and compared with the copies",
   crop="none: the full 362x362 image is shown for all three (one uniform rule)",
   display_window="one uniform linear gray window for all three: stored value 0 -> black, 127 -> white (vmin=0, vmax=127); display only, files unchanged",
   geometry="no rotation, mirroring, stretching or warping; aspect ratio 1:1 preserved"),
 busi=dict(dataset="BUSI, Hakusan copy /home/s2530007/BiUMamba/datasets/Dataset_BUSI_with_GT/malignant",
   split_evidence_reference="see /workspace/figures/fig2_3_candidates_20261214/fig2_3_candidates_source_record.json (busi.split_evidence): protocol busi_v1_clean, clean_manifest.csv sha256 33c4b57e8c48c86ba8ec9efdc5ee88cea07d6d6fa27c2c3bba8b3a1aa45fdd44, splits/train_groups.txt sha256 bcd469e897e735c9abbb0643d9a4b1ef7bfc4d5752015ffe6c472bb440cb6eba; all three cases are training-split malignant groups (group_0465, group_0330, group_0369)",
   test_access="No test-set file was accessed. Only the already copied training-split files from the candidate step were used; nothing new was read from the BUSI dataset on Hakusan except sha256sum of these same six training files.",
   crop_rule="per case: square crop centred on the GT-mask bounding box; side = max(bbox width, bbox height) + 2*pad, pad = 15% of the larger bbox side; shifted inside the image if it would cross a border; limited by the image size. The identical crop is applied to (b) and (c). Cropping only; no resizing distortion, no rotation/mirroring.",
   display="plain grayscale display of the stored 8-bit values (vmin 0, vmax 255); no intensity change, no enhancement",
   overlay="GT boundary = marching-squares isoline at level 0.5 of the binary mask, thin solid yellow #FFFF00 (line width 0.9 pt), no fill; vector in the PDF",
   geometry="original aspect ratio preserved"),
 sha256_all_match=bool(allok),
 notes=["Some BUSI images contain small scanner markers in a corner (part of the original image, left unchanged).",
        "PDF embeds the panel images at 600 ppi (resampled for display); text is vector."])
json.dump(rec, open(O/"fig2_3_v1_source_record.json", "w"), indent=1, ensure_ascii=False)
print("all_match", allok)
