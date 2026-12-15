# FractalDB-1k (official data) — prepared plan (NOT submitted, NOT downloaded, nothing written on Hakusan)
Prepared 2026-11-29 JST on the box. Target dir on Hakusan (future, new): /home/s2530007/BiUMamba/fractaldb1k_official_20261129/
Decision by Betsy (19:02): wait for the FDB-100 result first; prepare only. Cap: <= 72 h GPU time per pretrain run (incl. safety margin).

## FACTS (sources)
- Official FractalDB-1k: 1k categories x 1k instances = 1M images, 13 GB; FractalDB-60: 60k, 1.2 GB. https://hirokatsukataoka16.github.io/Pretraining-without-Natural-Images/#dataset
- Drive file (Betsy): https://drive.google.com/file/d/1KKqz0H7i_TXFMa2oJtcfry9bmAxyS_SS/view?usp=sharing ; page title "FractalDB-1k.tar.gz" (size not shown by Drive preview).
- Renderer defaults: exe.sh uses imagesize=362, patch_gray, 200000 iterations; make_fractaldb.py default 512; output names like 00000_00_count_0_flip0.png.
  https://github.com/hirokatsukataoka16/FractalDB-Pretrained-ResNet-PyTorch  (MIT code licence; data page has only a "Terms of use" disclaimer)
  => the real size/colour type of the tarball content is UNVERIFIED until extracted (extract script records PNG header stats).
- Our FDB-60/100 data: 256x256 8-bit grayscale PNG rendered natively at 256 px (make_us_fractaldb.py, no resize step).
- Hakusan: GPU-1A QOS MaxWall 7 d, MaxJobsPU 2, MaxSubmitPU 20; VM-CPU QOS MaxWall 7 d, MaxJobsPU 1, MaxSubmitPU 10; GPU nodes 2x A100, 52 CPU, ~515 GB RAM;
  scontrol shows TmpDisk=0 and TmpFS=/JOBs/tmpdir, which is on the shared Lustre (/JOBs, 236 T, 164 T free) => there is NO node-local scratch to stage to; reading from /home is fine.
- Measured basis: FDB-60 pretrain on RTX 4090: 157.5 img/s (380.9 s/epoch for 60k), 13.75 GB peak.

## ESTIMATES (central = 157.5 img/s; optimistic x0.8; pessimistic x1.35 = A100 range -20%..+35% in time)
| Version | images | epochs | samples seen | GPU-h central | optimistic | pessimistic | vs 72 h |
|---|---|---|---|---|---|---|---|
| A  full 1k x 1000 | 1,000,000 | **28** | 28.0 M | 49.4 | 39.5 | **66.7** | OK, 5.3 h margin |
| A' (step-matched to FDB-100) | 1,000,000 | 30 | 30.0 M | 52.9 | 42.3 | 71.4 | OK but 0.6 h margin (EPOCHS=30 override) |
| A  too tight | 1,000,000 | 32 / 40 | 32 / 40 M | 56.4 / 70.5 | 45.1 / 56.4 | 76.2 / 95.2 | exceeds |
| B  1k x 300 subset | 300,000 | **90** | 27.0 M | 47.6 | 38.1 | **64.3** | OK, 7.7 h margin |
| B  1k x 330 | 330,000 | 90 | 29.7 M | 52.4 | 41.9 | 70.7 | thin |
| B  1k x 400 | 400,000 | 90 | 36.0 M | 63.5 | 50.8 | 85.7 | exceeds |
Reference: FDB-100 chain (100k x 300 ep) = 30.0 M samples, 468,750 steps, 52.9 h central / 71.4 h pessimistic.
Per-epoch time: A 1.76 h central (2.4 h pessimistic); B 32 min central.
Recommendation: A = 28 epochs; B = N=300 per class, 90 epochs (same 90 epochs as FDB-60).
Calibration: after the first epochs of FDB-100 job 1145824 finish, read runs/pretrain_a1a2_100c_300ep_seed42_job1145824/pretrain/pretraining_history.json:
A100 img/s = 100000/seconds. Then epochs_A = floor(0.93*72h*3600*img_s_A100/1.35/1e6) (round down), N_B likewise. Change only EPOCHS / PER_CLASS in the launcher.

## Files
extract_fractaldb1k.slurm (VM-CPU) -> convert_fractaldb1k_256.py + .slurm (VM-CPU, 8 shards) -> pretrain_fractaldb1k_A_full1m.slurm / _B_sub300.slurm
(GPU-1A, 72 h, uses pretrain_fractaldb1k_resume.py) -> busi_from_fractaldb1k.slurm (+ train_busi_v1_clean_init_fdb1k.py; BUSI E2_modify_2, 300 ep, seed 42, val only, test never built).
DOWNLOAD_SCP_DO_NOT_RUN.txt, SUBMIT_COMMANDS_DO_NOT_RUN.txt, records/{DO_NOT_SUBMIT.txt, DIFF_*.diff}, SHA256SUMS.txt, tests/test_resume_and_convert.py.

## Pipeline details
- Resize 362 -> 256: convert('L'), whole image resized with PIL LANCZOS (anti-aliased, no crop; non-square would be short-side resize + centre crop). Intensities not normalised.
  FDB-60/100 were rendered natively at 256 px, so this one-off resize is the only way to give the model the same input size; the sparse 3x3 gray patches become
  smoother/darker lines after down-scaling (a style difference that cannot be removed).
- Subset (B): seeded sample per class (random.Random(f"42:{class}").sample), identical rule in converter and pretrain script (tested). "first N by sorted name" is offered
  but NOT recommended: official names start with the weight index, so it would cover only the first weight settings.
- Resume script differences vs pretrain_fractaldb100.py (see records/DIFF_pretrain_py_vs_fdb100.diff): counts parameterised; cosine T_max = total epochs; per-epoch full checkpoint
  (model+head, optimizer, scheduler, RNG states, history, config; atomic; .prev kept); randomness re-seeded per epoch from (seed, epoch, sample index); persistent workers off;
  clean stop when the next epoch would exceed the 71 h budget. Encoder, loss, optimiser, lr, augmentation, batch, fp32, seed unchanged. GradScaler: none (fp32).
- Tests (CPU, synthetic, stub model, bitwise): 4 ep straight == 2+2 resumed; 1+2+1 with workers 2/0/3 identical; corrupt latest -> .prev fallback identical; time-budget stop+resume identical;
  config change / wrong counts hard-fail; converter subset == pretrain subset; conversion byte-deterministic.

## Risks
1. Drive: large-file confirm page, daily download quota ("too many users"), partial file -> gzip -t + sha256 on Mac and Hakusan; fallback "Make a copy" into Betsy's Drive.
2. Tarball layout/contents unverified: class dir names, 1000 x 1000 count, image size/colour type. Scripts assert 1000 x 1000 and stop (no auto-fix).
3. 1M small files on Lustre: extract/convert/ImageFolder scan (a few minutes at job start) are slow but one-off; training needs only ~160 file reads/s. Space: 13 GB tar + ~13-16 GB raw + ~10-15 GB 256 px (estimates).
4. No node-local scratch (TmpFS is Lustre) -> no staging step; if throughput < estimate, loader CPU (8 workers) is the first suspect.
5. Resume: exact on CPU stub; on GPU the VSSM selective-scan kernel may be non-deterministic, so resumed segments are equivalent in distribution, not necessarily bitwise. A killed segment loses at most 1 epoch (A: <=2.4 h).
6. 72 h cap uses an A100 throughput that is NOT measured (basis is a 4090). Calibrate on 1145824 before submitting.
7. QOS: each version needs 2 GPU-1A submit slots (pretrain + BUSI), +1 per resume segment; user has 17/20 submitted (18:58 JST). Run A and B sequentially.
## Confounds vs FDB-60 / FDB-100 (cannot be removed; must be stated in the thesis)
- Epochs: FDB-60 = 90 ep on a 4090; FDB-100 = 300 ep on A100; A = 28 ep; B = 90 ep. Samples seen: 5.4 M / 30 M / 28 M / 27 M. Cosine schedule length differs.
- Style: official gray patch fractals (362 px, resized) vs our own IFS renderer (ctrl) / ultrasound-like A1+A2 (native 256 px). Classes 1000 vs 60/100.
- Same: encoder [2,2,2,2], pretrain script family, augmentation, batch 64, fp32, AdamW, seed 42 first, BUSI fine-tune script/seeds, val-only selection (test never used). Seeds 3407/2026 only for the final table.
