# profiling_20261127 (prepared 2026-11-27 JST; NOT RUN, NOT SUBMITTED)

Files
- profile_scan_models.py   profiler / latency / memory script (imports models from the frozen Phase-2 tree; no source edits)
- run_profile_a100.slurm   GPU-1A A100, 30 min, job-local repo copy, same conda env as phase2_train.slurm
- logs/                    slurm logs (must exist before sbatch)
- results_<UTC>_job<ID>/   created by the script at run time: run_meta.json, results.json,
                           latency_memory_profile_summary.csv, top_ops_and_kernels.csv, train_memory.csv, traces/*.json.gz

Models (same source tree, scan_fusion): VM-UNet(E1)=original, BiUMamba=grouped_2d_bidirectional_sum,
G4-Single=grouped_4_single, G4-Paired=grouped_4_paired; optional E1-Narrow (expand=1.5).
Input 1x3x224x224, Synapse head (9 classes), eval mode, random init, torch.no_grad.

Run later:  sbatch /home/s2530007/BiUMamba/profiling_20261127/run_profile_a100.slurm
Notes
- Latency/memory are hardware-dependent: all models are measured in the same job on the same GPU.
- Profiler durations are inflated by profiler overhead: use kernel counts and shares, not absolute ms.
- Kernel categories come from kernel-name keywords (approximate); op-level layout share comes from aten op self-CUDA time.
- AMP rows may fail (the frozen training config has amp=False); failures are recorded, not fatal.
