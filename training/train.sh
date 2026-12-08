#!/bin/bash
# training/train.sh - Ready-to-run job: fine-tune Qwen2.5-0.5B on wikitext, one GPU,
# bf16 mixed precision.
# Usage: sbatch training/train.sh
#        sbatch --constraint=MI250 --cpus-per-task=8 training/train.sh   # MI250X
# Ref: https://pytorch.org/docs/stable/amp.html
#SBATCH --account=<project>
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --time=00:15:00
#SBATCH --job-name=train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source env.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python training/train.py