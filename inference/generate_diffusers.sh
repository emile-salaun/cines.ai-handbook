#!/bin/bash
# inference/generate_diffusers.sh - Ready-to-run job: image generation with Diffusers on
# one GPU, black-forest-labs/FLUX.1-schnell.
# Before: hf download black-forest-labs/FLUX.1-schnell --exclude "flux1-schnell.safetensors" --exclude "ae.safetensors"
# Usage: cd inference && sbatch generate_diffusers.sh
#        sbatch --constraint=MI250 --cpus-per-task=8 inference/generate_diffusers.sh   # MI250X
# Ref: https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --time=00:20:00
#SBATCH --job-name=generate_diffusers
#SBATCH --output=%x_%j.out

set -eo pipefail
# Python environment: Adastra's prebuilt one. EDIT if yours is elsewhere.
# uv environment instead: module purge; source <dir>/bin/activate
# shellcheck source=/dev/null
source "${WORKDIR}/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay"
set -u

# Per-job MIOpen cache on node-local /tmp (compute nodes only; mktemp: random
# name, mode 700, so another user cannot create it in advance).
if [[ -n "${SLURMD_NODENAME:-}" ]]; then
    if _miopen="$(mktemp -d "/tmp/${USER}-miopen-${SLURM_JOB_ID:-step}-XXXXXXXX")"; then
        export MIOPEN_USER_DB_PATH="${_miopen}" MIOPEN_CUSTOM_CACHE_DIR="${_miopen}"
    fi
    unset _miopen
fi

export HF_HOME="${HF_HOME:-${WORKDIR}/hf}"   # where `hf download` put the model
export HF_HUB_OFFLINE=1                      # no internet on compute nodes

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python generate_diffusers.py "$@"