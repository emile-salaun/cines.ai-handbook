#!/bin/bash
# inference/generate_diffusers.sh - Ready-to-run job: image generation with Diffusers on
# one GPU, black-forest-labs/FLUX.1-schnell.
# Before: hf download black-forest-labs/FLUX.1-schnell --exclude "flux1-schnell.safetensors" --exclude "ae.safetensors"
# Usage: sbatch inference/generate_diffusers.sh
#        sbatch --constraint=MI250 --cpus-per-task=8 inference/generate_diffusers.sh   # MI250X
# Ref: https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation
#SBATCH --account=<project>
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --time=00:20:00
#SBATCH --job-name=generate_diffusers
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source env.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python inference/generate_diffusers.py