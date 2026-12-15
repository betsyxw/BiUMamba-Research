# FractalDB-1k official data: download + transfer log (all times JST, 2026-11-29)
Approved by Betsy 19:41 (via Grok Bot): copy scripts to Hakusan, download official data on the Mac, transfer; NO training, NO sbatch.
- Source: Google Drive id 1KKqz0H7i_TXFMa2oJtcfry9bmAxyS_SS, file name FractalDB-1k.tar.gz (Content-Disposition), via curl -L -C - (drive.usercontent.google.com/download?...&confirm=t); no HTML/quota page; HTTP 206 probe then 200.
- Download: started Sun Nov 29 19:43:21 JST 2026, finished Sun Nov 29 19:52:05 JST 2026; Mac dir /Users/xuwen/fractaldb1k_download_20261129
- Byte size (Mac): 14106156388  (Content-Length / Content-Range total: 14106156388)
- gzip -t (Mac): gzip_t_OK
- sha256 (Mac): 1afb2d72187f2fb6fb03fedb782d8b0227e9e050a893c02febc362393754205b  FractalDB-1k.tar.gz
- rsync -av --partial --ignore-existing (Mac -> Hakusan /home/s2530007/BiUMamba/fractaldb1k_official_20261129/data_raw/): started Sun Nov 29 19:53:40 JST 2026; finished 2026-11-29 20:58 JST (xfer#1, 14106156388 bytes, 1h04m41s)
- Hakusan size: 14106156388 (stat); sha256 (see records/hakusan_sha256_check.txt, computed 20:58-20:59 JST): 1afb2d72187f2fb6fb03fedb782d8b0227e9e050a893c02febc362393754205b -> MATCH
- tar listing (first 40 entries, NOT extracted): records/tar_head.txt. Top level dir: FractalDB-1k/ ; class dirs like FractalDB-1k/00168/ ; files <class>_<WW>_count_<c>_flip<f>.png
- Free space: Mac 488Gi ; Hakusan /home 261T free of 1.1P (no quota)
- Script copy: 18 files, sha256sum -c SHA256SUMS.txt all OK on Hakusan (19:43 JST); _hakusan_src/ not copied.
- Queue check after transfer (squeue totals: all / GPU-1A / VM-CPU): 17 17 0 -> no job was submitted by this task.
- KNOWN MISMATCH: extract_fractaldb1k.slurm (v1, unchanged) reads $N/download/FractalDB-1k.tar.gz and exits 73 if data_raw/ exists. The tarball is in data_raw/.
  FIX (new file, v1 kept): extract_fractaldb1k_v2_from_data_raw.slurm reads data_raw/FractalDB-1k.tar.gz and extracts into data_extracted/. See records/DIFF_extract_v2_vs_v1.diff. Not submitted.
