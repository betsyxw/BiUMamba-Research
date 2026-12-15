# SUBMIT_LOG_20261130

Recorded on Hakusan. All times are JST (Asia/Tokyo). New file; no existing file was overwritten.

## Approval

- Betsy (user, msg t84u, 2026-11-30): approved submitting VM-CPU extract + 256 px conversion now.
- Training / GPU jobs were not approved and were not submitted.
- SUBMIT_COMMANDS_DO_NOT_RUN.txt still names extract_fractaldb1k.slurm (v1). This submit used extract_fractaldb1k_v2_from_data_raw.slurm instead, because the tarball is in data_raw/ and v1 would exit 73 if data_raw/ exists.

## Pre-submit checks (2026-11-30 05:11 JST)

- sha256sum -c SHA256SUMS.txt: all OK (including convert_fractaldb1k_256.slurm and convert_fractaldb1k_256.py)
- sha256sum -c SHA256SUMS_addendum.txt: all OK (including extract_fractaldb1k_v2_from_data_raw.slurm)
  - extract_fractaldb1k_v2_from_data_raw.slurm = 2b8c67ff453396d1363926d78573169e56ea911ee1cd793db873525b7cd6371a
  - convert_fractaldb1k_256.slurm = c3e16c0d2b584bdc46322498583ac7d4b4193858b0b780ca855969b48e817f25
  - convert_fractaldb1k_256.py = dfa039522dd364b9532039bc85adc2a3ae7792ec66e1bd1e6428e8c13d6d0f42
- bash -n on both slurm scripts: OK; python -m py_compile convert_fractaldb1k_256.py: OK
- Path check: v2 reads data_raw/FractalDB-1k.tar.gz and extracts to data_extracted/; writes records/RAW_ROOT.txt. convert_fractaldb1k_256.slurm reads SRC from records/RAW_ROOT.txt (no hardcoded download/ or data_raw/ input). Paths are consistent. No in-place edits.
- Note only: a comment in the v2 script header still says "extract to data_raw/"; the code uses data_extracted/. Comment was not edited.
- data_extracted/ and data256/ were absent. records/RAW_ROOT.txt was absent.
- data_raw/FractalDB-1k.tar.gz size = 14106156388 bytes (same as the Mac copy).
- VM-CPU QOS: MaxJobsPU=1, MaxSubmitPU=10, MaxWall=7-00:00:00. No existing VM-CPU jobs for s2530007.
- Created new directory logs/ (was missing; both slurm scripts write --output/--error under logs/).

## Exact commands and job IDs

Working directory: /home/s2530007/BiUMamba/fractaldb1k_official_20261129

```
sbatch --parsable extract_fractaldb1k_v2_from_data_raw.slurm
# jobid 1159001  submitted at 2026-11-30 05:12:14 JST
sbatch --parsable --dependency=afterok:1159001 convert_fractaldb1k_256.slurm
# jobid 1159002  submitted at 2026-11-30 05:12:14 JST
```

- Extract job: 1159001  (extract_fractaldb1k_v2_from_data_raw.slurm, partition=VM-CPU, job-name=fdb1k-extract2, time=04:00:00, cpus=2, mem=8G)
- Convert job: 1159002  (convert_fractaldb1k_256.slurm, partition=VM-CPU, job-name=fdb1k-conv256, dependency=afterok:1159001, time=06:00:00, cpus=8, mem=32G)
- Convert uses default PER_CLASS=0 so output will be data256/full (1000 classes x 1000, 256 px gray). No --export PER_CLASS was set.
- No GPU job and no pretrain/BUSI job was submitted.

## Post-submit queue (this record)

See the squeue snapshot appended below at write time.


## squeue snapshot immediately after submit

```
2026-11-30 05:12:14 JST
             JOBID                 NAME    STATE       TIME     NODELIST(REASON)  PARTITION DEPENDENCY
           1159001       fdb1k-extract2  PENDING       0:00               (None)     VM-CPU (null)
           1159002        fdb1k-conv256  PENDING       0:00         (Dependency)     VM-CPU afterok:1159001(unfulfilled)
```
