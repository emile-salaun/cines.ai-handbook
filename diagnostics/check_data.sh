#!/bin/bash
# diagnostics/check_data.sh - Ready-to-run job: offline load of the handbook model and
# dataset, one GPU. Needs check_data.py in the same directory, where you submit it.
# Usage: sbatch check_data.sh [options of check_data.py]
#        sbatch --constraint=MI250 --cpus-per-task=8 check_data.sh   # MI250X
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/data_storage_and_transfers/index.html
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --job-name=check_data
#SBATCH --output=%x_%j.out

set -eo pipefail
# Python environment: Adastra's prebuilt one. EDIT if yours is elsewhere.
# uv environment instead: module purge; source <dir>/bin/activate
# shellcheck source=/dev/null
source "${WORKDIR}/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay"
set -u

export HF_HOME="${HF_HOME:-${WORKDIR}/hf}"   # where `hf download` put the model
export HF_HUB_OFFLINE=1                      # no internet on compute nodes
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${SCRATCHDIR}/hf/datasets}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python check_data.py "$@"