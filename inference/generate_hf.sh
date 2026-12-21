#!/bin/bash
# generate_hf.sh - Batch generation with Transformers on one GPU. Needs generate_hf.py
# in the same directory, where you submit it.
# Before: hf download Qwen/Qwen2.5-0.5B-Instruct   (login node, same HF_HOME as below)
# Usage: sbatch generate_hf.sh [options of generate_hf.py]
#        sbatch --constraint=MI250 --cpus-per-task=8 generate_hf.sh   # MI250X
# Ref: https://huggingface.co/docs/transformers/main_classes/text_generation
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --job-name=generate_hf
#SBATCH --output=%x_%j.out

set -eo pipefail

# Python environment: Adastra's prebuilt one. EDIT if yours is elsewhere.
# uv environment instead: module purge; source <dir>/bin/activate
# shellcheck source=/dev/null
source "${WORKDIR}/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay"

export HF_HOME="${HF_HOME:-${WORKDIR}/hf}"   # where `hf download` put the model
export HF_HUB_OFFLINE=1                      # no internet on compute nodes
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python generate_hf.py "$@"