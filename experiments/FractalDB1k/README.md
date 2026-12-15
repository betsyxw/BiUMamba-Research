# FractalDB-1k code (pre-training and downstream fine-tuning)

Added 2026-12-15. Copied read-only from Hakusan (~/BiUMamba/fractaldb1k_official_20261129 and ~/BiUMamba/finetune_fdb1k_prep_20261207).

- pretrain/: official FractalDB-1k extraction and 256 px conversion, B_sub300 pre-training scripts and slurm files (resume script
  pretrain_fractaldb1k_resume.py), SHA256 lists, tests. B_sub300 membership follows select_per_class: sorted(random.Random("42:<class>").sample(range(n), 300)).
- finetune/: ACDC (train_acdc25_fdb1k.py), Synapse (train_synapse_transfer_fdb1k.py), BUSI (train_busi_v1_clean_init_fdb1k.py),
  evaluate_single_run_fdb1k.py, guard_fdb1k_encoder.py and the slurm files. diffs/ show each change against the FractalDB-60 scripts in reference_fdb60/.
- records/: download and submit logs (text), no data files.
Results: ../../results/fdb1k_final_20261213/.

