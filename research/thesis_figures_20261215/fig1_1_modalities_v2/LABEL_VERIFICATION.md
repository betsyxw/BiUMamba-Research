# Figure 1.1 v2 - label-mapping verification (2026-12-14 JST)

All reads were read-only (Hakusan: ls/cat/sha256sum/python-read; nothing written there).

## Synapse (8 classes)
- Frozen mapping: Hakusan ~/BiUMamba/repos/BiuCandidate_C01/research/protocols/synapse_v1/EVALUATION_POLICY.md and evaluate_synapse_nifti.py (ORGANS dict):
  1 Aorta, 2 Gallbladder, 3 Left Kidney, 4 Right Kidney, 5 Liver, 6 Pancreas, 7 Spleen, 8 Stomach (0 background).
  This is the numbering of the 8-class TransUNet-style data used for training (it is NOT the 13-class BTCV numbering 1 spleen, 2 right kidney, 3 left kidney ...).
- Data check (Hakusan ~/BiUMamba/datasets/Synapse/train_npz, train cases 0005/0006/0007/0009, slice stacks, array = [patient R->L, anterior->posterior]):
  - label 5 (Liver) has the largest volume; label 1 (Aorta) is a long thin tube (59-110 slices); label 2 (Gallbladder) is the smallest/shortest.
  - Row (R->L) centroid, liver side vs spleen side (case0005 / 0006 / 0007): Liver 184/198/164, Right kidney (4) 128/184/173 (same side as liver);
    Spleen (7) 371/369/407, Left kidney (3) 335/349/384 (same side as spleen).  => 4 = RIGHT kidney, 3 = LEFT kidney. Matches the policy and the figure legend.
  - Case0009 shows an unusually large label-7 volume (1.29 M voxels, 106 slices); it was NOT used.
  - Displayed slice (case0007 slice 98): all 8 labels present; with array.T the liver is on image left, spine at the bottom, aorta anterior of the spine,
    label 4 lies under the liver (right kidney), label 3 on the spleen side (left kidney).
- Colours kept from the original figure: Aorta #e41a1c, Gallbladder #ffd92f, Left kidney #377eb8, Right kidney #4dd0e1, Liver #ff7f00, Pancreas #e7298a, Spleen #984ea3, Stomach #4daf4a.
- Original figure: colour <-> organ names were correct (right kidney cyan next to the liver, left kidney blue near the spleen). The only anatomical issue is that the original CT
  panel looks vertically flipped (CT table arc at the top, anterior at the bottom). v2 uses the standard radiological orientation.

## ACDC (3 classes)
- Hakusan .../acdc_v1/PREPROCESSING_POLICY.md: 0 background, 1 right ventricle, 2 myocardium, 3 left ventricle; ORGAN_NAMES in validation_acdc_v1.py / acdc_offline_evaluate_and_visualize.py: {1 right_ventricle, 2 myocardium, 3 left_ventricle}.
- Data check on 8 train patients (patient002-009, ED, max-area slice): for every patient 100 % of the 2-px ring around label 3 is label 2 (LV cavity surrounded by myocardium), and label 1 lies on the opposite (RV) side
  of the LV in the array.T view. => 1 = RV, 2 = MYO, 3 = LV confirmed.
- Colours kept: RV #ec6065, MYO #43b87f, LV #488ad6. Original figure legend was correct.

## BUSI
- Single class (lesion). Mask value >127 = lesion. Colour: yellow #F5D033 (thesis Fig. 6.8/6.9 GT/TP colour).
- Case chosen from the VALIDATION split of the frozen busi_v1_clean protocol (clean_manifest.csv; test rows were removed before use; test_groups.txt never opened).

