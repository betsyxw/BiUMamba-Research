# Figure 6.8 case-selection rule (written 2026-12-13 ~21:20 JST, BEFORE any per-case result or image was seen)
Data: per_case_val.csv from this job (BUSI v1_clean validation split only, 46 lesion-positive cases; normal cases excluded).
Displayed seed: 3407 (primary, declared now). Seed 42 is used only as a consistency check.
Delta(g, s) = Dice_FDB1k(g, s) - Dice_ImageNet(g, s).
1. Benign improvement cases (2): benign cases ranked by Delta(g,3407) descending, keeping only cases with Delta(g,42) > 0; take the top 2.
2. Malignant improvement case (1): same rule among malignant cases; take the top 1.
3. Hard case A (1): the lesion-positive case with the most negative Delta(g,3407) (ImageNet better), any class.
4. Hard case B (1): among remaining cases, the one with the lowest max(Dice_ImageNet, Dice_FDB1k) at seed 3407 (both models struggle).
Ties: smaller group_id. If a rule-1/2 list is empty after the seed-42 filter, fall back to seed 3407 only and say so in the caption.
Report for every displayed case both seeds' Dice, and the fraction of all 46 cases with Delta>0 at each seed, so the selection is in context.
