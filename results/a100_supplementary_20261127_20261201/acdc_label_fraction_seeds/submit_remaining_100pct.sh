#!/bin/bash
# NOT YET RUN. Submits the 6 ACDC 100% jobs blocked by QOSMaxSubmitJobPerUserLimit (20 jobs/user) on 2026-11-27.
set -euo pipefail
cd /home/s2530007/BiUMamba/acdc_label_fraction_seeds_20261127
for s in 3407 2026; do for c in scratch imagenet fractaldb60; do
  id=$(sbatch --parsable --job-name=acdc100-${c:0:3}-$s --export=ALL,CONDITION=$c,SEED=$s,FRACTION=100 run_acdc_label_fraction.slurm)
  echo "fraction=100 condition=$c seed=$s job_id=$id" | tee -a submissions.txt
done; done
