#!/bin/bash
# diagnostics/check_dist.sh - Ready-to-run job: process placement and RCCL all_reduce,
# all GPUs of a node. Needs check_dist.py in the same directory, where you submit it.
# Usage: sbatch check_dist.sh
#        sbatch --constraint=MI250 --gpus-per-node=8 check_dist.sh   # MI250X
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/software_stack/libraries/index.html
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --job-name=check_dist
#SBATCH --output=%x_%j.out

set -eo pipefail
# Python environment: Adastra's prebuilt one. EDIT if yours is elsewhere.
# uv environment instead: module purge; source <dir>/bin/activate
# shellcheck source=/dev/null
source "${WORKDIR}/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay"
set -u

export HF_HOME="${HF_HOME:-${WORKDIR}/hf}"   # where `hf download` put the model
export HF_HUB_OFFLINE=1                      # no internet on compute nodes

cores="$(lscpu --parse=CORE | grep -v '^#' | sort -u | wc -l)"
export OMP_NUM_THREADS=$((cores / SLURM_GPUS_ON_NODE))

torchrun --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE}" check_dist.py "$@"