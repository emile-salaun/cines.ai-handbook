#!/bin/bash
# slurm/single_node.sh - Template: torchrun on all GPUs of one node.
# Usage: mkdir -p jobs && cp slurm/single_node.sh jobs/my_job.sh, adapt the EDIT lines,
#        sbatch jobs/my_job.sh
# MI250X: --constraint=MI250 --gpus-per-node=8
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/user_support/index.html
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300            # EDIT: node type, MI300 (MI300A) or MI250 (MI250X)
#SBATCH --nodes=1                     # one node
#SBATCH --gpus-per-node=4             # EDIT: all GPUs of the node, 4 (MI300A) or 8 (MI250X)
#SBATCH --exclusive                   # whole node: all its cores and memory
#SBATCH --time=00:15:00               # EDIT: maximum run time (HH:MM:SS); the job is killed after it
#SBATCH --job-name=my_job             # EDIT: name shown by squeue and used for the log file
#SBATCH --output=logs/%x_%j.out       # log file: logs/<job name>_<job id>.out
#SBATCH --error=logs/%x_%j.out        # errors in the same file

set -eo pipefail                     # stop at the first error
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

# CPU threads per process: the node's physical cores shared between its GPUs
# (24 on MI300A, 8 on MI250X).
cores="$(lscpu --parse=CORE | grep -v '^#' | sort -u | wc -l)"
export OMP_NUM_THREADS=$((cores / SLURM_GPUS_ON_NODE))

# EDIT: your script. torchrun starts one process per GPU of the node.
torchrun --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE}" my_script.py --my-arg 1