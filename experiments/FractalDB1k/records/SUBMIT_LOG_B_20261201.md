# SUBMIT_LOG_B_20261201.md

Submitted FractalDB-1k **version B** pretraining only (no BUSI fine-tune, no version A, no other GPU job).
Approval: Betsy, msg t90u, 2026-12-01 09:51 JST — "提交 B 版，先去排队" (waives the earlier wait-for-FDB-100 condition for submission only).

## Times (JST, Asia/Tokyo)

- Submit start / done: 2026-12-01 09:53:39 JST
- Job id: **1168421**
- Command (run from `/home/s2530007/BiUMamba/fractaldb1k_official_20261129`):

```
sbatch --parsable pretrain_fractaldb1k_B_sub300.slurm
```

- No `--dependency` on FDB-100 (1145824 / 1145825) or on the already-finished convert job 1159002.
- No resume segment was pre-submitted. The prepared design resumes later, only if this first segment writes `INCOMPLETE_NEEDS_RESUME.txt` or times out:

```
sbatch --export=ALL,RESUME_JOB=1168421 pretrain_fractaldb1k_B_sub300.slurm
```

  That resume command was **not** run today.

## Pre-submit checks

- `sha256sum -c SHA256SUMS.txt` and `SHA256SUMS_addendum.txt`: all OK, including
  - `pretrain_fractaldb1k_B_sub300.slurm` = `0eb9f387bbf1468c038815c846e80c8adfe3cc996e28f15bd0ad270adad7b77c`
  - `pretrain_fractaldb1k_resume.py` = `b6278a1538ac26f1c16cf73d0a900745dd148d761844556829c6e6a380f2cb3a`
- `bash -n pretrain_fractaldb1k_B_sub300.slurm`: OK
- Dry-run: the Python script has no dry-run flag (only test-only `--device cpu` / `--arch stub` / `--stop-after-epochs`, which were not used). Skipped.
- Data root in the launcher: `/home/s2530007/BiUMamba/fractaldb1k_official_20261129/data256/full`
  - 1000 class dirs; convert job 1159002 log (2026-11-30 09:28:33 JST): `classes=1000 png=1000000`, header check OK (256x256, 8-bit grayscale).
- Repo and env exist: `/home/s2530007/BiUMamba/repos/ACDC_fractaldb60_25pct_exec` (has `models/vmunet`), conda env `vmunet-py38`.
- Output dir (created by the job, did not exist before submit; `runs/` itself also did not exist):
  `/home/s2530007/BiUMamba/fractaldb1k_official_20261129/runs/pretrain_B_sub300_90ep_seed42_job1168421`
- QOS / partition: `#SBATCH --partition=GPU-1A`, `#SBATCH --time=3-00:00:00` (72 h). Partition default QoS is `gpu-1a`. QoS MaxWall = 7-00:00:00, MaxJobsPU = 2, MaxSubmitPU = 20. Request: 1 node, 8 CPU, 64G, 1 x nvidia_a100 (within MaxTRES cpu=26,mem=256G,node=1).
- Internal stop: `--time-budget-sec 255600` = 71 h. Script exits 0 with `INCOMPLETE_NEEDS_RESUME.txt` if the next epoch would not fit.
- Submitted count before submit: 4. After this job: 5 (<= 20). Running: 0 (<= 2). Existing pending jobs 1145351, 1145352, 1145824, 1145825 were not touched.

## Sampling (unchanged; not redesigned)

Launcher: `--num-classes 1000 --expect-per-class 1000 --per-class 300 --select-seed 42 --seed 42 --epochs 90`.

Method is **by file, not by base image**, in `select_per_class()` of `pretrain_fractaldb1k_resume.py`:

1. `ImageFolder` lists all files (sorted by class, then path).
2. Each class must have exactly 1000 images (`expect-per-class 1000`); otherwise the script hard-fails.
3. For each class, take a seeded sample of 300 file indices:

   `sorted(random.Random(f"{select_seed}:{class_name}").sample(range(n_class), per_class))`

   with `select_seed=42` and `class_name` = the class directory name (e.g. `00000`).
4. Selected files are kept in path-sorted order among the chosen indices. Total used samples: 1000 x 300 = 300,000.

Caveat: official names are `{class}_{weight}_count_{i}_flip{0-3}.png` (250 bases x 4 flips per class). A 300-file sample can therefore include more than one flip of the same base image. This is the prepared design; it was not changed.

## Time estimate (not yet calibrated on A100)

- 300,000 images x 90 epochs = 27.0 M samples seen.
- Basis: FDB-60 on RTX 4090 at 157.5 img/s. A100 range −20% to +35% in time (from README_PLAN.md).
  - central ~47.6 h; optimistic ~38.1 h; pessimistic ~64.3 h. All under the 72 h cap (pessimistic margin ~7.7 h).
- FDB-100 job 1145824 is still pending, so A100 throughput is not yet measured. This remains an estimate.

## Scripts used (no new copies; no in-place edits)

- `pretrain_fractaldb1k_B_sub300.slurm`
- `pretrain_fractaldb1k_resume.py`

## Resubmit 2026-12-03T15:40:45+0900 (Betsy approved, t110u)
- 1168421 FAILED at 0 s, exit 2: SEG=$(ls ... | wc -l) under set -euo pipefail (ls returned 2, no STARTED files on first run). Empty run dir kept: runs/pretrain_B_sub300_90ep_seed42_job1168421.
- Fix: new pretrain_fractaldb1k_B_sub300_v2.slurm (SEG line uses find). Preamble simulated in /tmp: OK; original line reproduces exit 2. pretrain_fractaldb1k_resume.py py_compile OK, unchanged.
- Submitted: 1185067. No retry on failure.

## V1/V3 preparation 2026-12-05 (JST) (Betsy approved, t119u; option (c) at 20:57: keep 1185067 running)
- 1185067 (V0 config) is NOT cancelled. It was already RUNNING since 20:14 JST. Betsy chose to keep it. 1185068 and 1185069 not touched.
- New files only. Originals unchanged: pretrain_fractaldb1k_resume.py sha256 b6278a15...2cb3a, v2 slurm 0b6525ee...325df (sha256sum -c OK).
- pretrain_fractaldb1k_resume_v1v3.py = copy of pretrain_fractaldb1k_resume.py, built by records/v1v3_20261205/make_v1v3_py.py. Full diff: records/v1v3_20261205/DIFF_resume_v1v3_vs_orig.diff.
  - New flag --variant {V0,V1,V3}. Default V0 = original. V0 keeps the original config dict.
  - V1: per-step linear warmup, lr = cosine_lr * min(1, (global_step+1)/100), same form as probe_collapse.py. Plus clip_grad_norm_(all params, 1.0) after backward.
  - The cosine lr is restored before scheduler.step(), so the per-epoch cosine is unchanged.
  - V3: transforms.Normalize([0.34]*3, [0.13]*3) after ToTensor, as in the probe.
  - global_step is saved in latest_resume.pth and checked on resume. Variant and constants are written to run_config.json (config dict) for V1/V3.
  - Test-only flag --trace-steps N.
- pretrain_fractaldb1k_B_sub300_V1.slurm / _V3.slurm = copies of the v2 slurm. Only changes: job name fdb1k-V1/fdb1k-V3, SCRIPT=..._v1v3.py, VARIANT=V1/V3 (passed as --variant, part of TAG).
  - Run dir: runs/pretrain_B_sub300_90ep_V1_seed42_job<id>. Same time limit (3-00:00:00) and budget (255600 s). bash -n OK. No ls|wc lines (find only).
- V3 stats check (records/v1v3_20261205/v3_input_stats.py, output v3_input_stats_output.json): 2000 seeded images from the exact 300k training subset, exact transform before Normalize.
  - mean 0.1026, std 0.1414 (target 0.34 / 0.13). |dmean| 0.237 > 0.05 -> FAIL. V3 is NOT submitted. Betsy decides.
- CPU dry run (records/v1v3_20261205/dryrun_v2.sh, output dryrun_v2_output.txt; tiny ImageFolder of 32 symlinked real images, stub arch, batch 1, 32 steps/epoch).
  - First try dryrun.sh died at exit 141 (SIGPIPE: find|sort|head under pipefail in my own test script, while making the tiny data). Its dir dryrun/ is kept. Fixed in the new file dryrun_v2.sh.
  - V0 default vs original script: identical loss/acc/lr per epoch, identical run_config and identical final checkpoint sha256.
  - V1: lr step0 1e-05, step1 2e-05; step50 = cosine(ep2) x 0.51; clip called every step.
  - V1 resume after epoch 2: global_step 64 restored, lr = cosine(ep3) x 0.65, so warmup was not repeated. Steps 100/101 = plain cosine lr. Per-epoch lr equals the plain cosine.
  - V3: input mean 0.074 -> -2.05 (normalised). A resume with a different variant fails with a config mismatch (as designed).
  - Real model: VMambaEncoderClassifier(1000) imports and builds on CPU with cwd=$REPO (14,523,016 params). The GPU path is not tested.
- Hashes of all new files: SHA256SUMS_B_V1V3.txt.
- 2026-12-05T21:03:59+0900: sbatch pretrain_fractaldb1k_B_sub300_V1.slurm -> job 1220556 (fdb1k-V1). Submitted once. No retry on failure. V3 not submitted (stats check failed).

## V3b 2026-12-05 (JST) (Betsy t119u; her card at 21:04: V3 uses the FDB-1k measured constants mean 0.10, std 0.14)
- Reason: the V3 stats check (see section above) gave mean 0.1026 / std 0.1414, far from 0.34/0.13. V3 (0.34/0.13) was NOT submitted. V1 job 1220556 and its files are untouched.
- New files only: pretrain_fractaldb1k_resume_v1v3b.py (built by records/v3b_20261205/make_v1v3b_py.py from v1v3.py), pretrain_fractaldb1k_B_sub300_V3b.slurm.
  - v1v3.py, _V3.slurm and all earlier files unchanged (SHA256SUMS_B_V1V3.txt re-checked OK before and after).
  - Diff v1v3b vs v1v3 (records/v3b_20261205/DIFF_v1v3b_vs_v1v3.diff): only the norm constants (default 0.10/0.14) and new args --norm-mean/--norm-std (V3 only). Constants are written to run_config.json (input_norm_mean_std).
  - Slurm diff vs _V3.slurm: job name fdb1k-V3b, SCRIPT=..._v1v3b.py, TAG=B_sub300_90ep_V3b. Run dir runs/pretrain_B_sub300_90ep_V3b_seed42_job<id>. Time limit and budget unchanged. bash -n OK. Only find|wc -l pipes (safe).
- Stats check (records/v3b_20261205/v3b_input_stats.py, output v3b_input_stats_output.json): 2000 seeded images (876 classes) from the exact training subset, with Normalize(0.10, 0.14): post-norm mean 0.0245, std 1.0152.
- CPU dry run (dryrun_v3b.sh, dryrun_output.txt; 32 symlinked real images, stub arch, batch 1): v1v3b V0 and V1 give identical history and run_config to v1v3. V3 default constants 0.10/0.14, override works, resume restores global_step 32. Real model builds on CPU (14,523,016 params). GPU path not tested.
- Hashes: SHA256SUMS_B_V3b.txt.
- Observed 1185067 epoch 1 (V0, read only): loss 6.9224, acc 0.12%, 3037 s, 98.8 img/s (about 76 h for 90 epochs).
- 2026-12-05T21:08:43+0900: sbatch pretrain_fractaldb1k_B_sub300_V3b.slurm -> job 1220587 (fdb1k-V3b). Submitted once. No retry on failure.
