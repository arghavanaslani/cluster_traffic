#!/bin/bash
# Only if the cluster uses SLURM: sbatch job.slurm   (adapt partition / time to your cluster)
#SBATCH --job-name=stk-traffic
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --time=09:00:00
#SBATCH --output=slurm-%j.out
## if only GPU partitions are allowed, uncomment (the GPU itself is not used):
##SBATCH --gres=gpu:1
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python traffic_search.py --hours 8 --out out
