#!/bin/bash
# vllm_batch.sh - Batch generation with vLLM on all GPUs of the job
# (tensor parallel within a node, pipeline parallel across nodes),
# Qwen/Qwen2.5-32B-Instruct. Needs vllm_batch.py in the same directory,
# where you submit it.
# Before: hf download Qwen/Qwen2.5-32B-Instruct   (login node, about 65 GB)
# Usage: sbatch vllm_batch.sh [options of vllm_batch.py]
#        sbatch --constraint=MI250 --gpus-per-node=8 vllm_batch.sh   # MI250X
#        sbatch --nodes=2 vllm_batch.sh   # 2 nodes: tensor parallel 4 x pipeline parallel 2 (MI300A)
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=vllm_batch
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
# Compile caches of vLLM and Triton (default in $HOME, which is small).
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${SCRATCHDIR}/.vllm_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRATCHDIR}/.triton_cache}"

cores="$(lscpu --parse=CORE | grep -v '^#' | sort -u | wc -l)"
export OMP_NUM_THREADS=$((cores / SLURM_GPUS_ON_NODE))

# Ray, imported by vLLM even when unused, refuses ROCR_VISIBLE_DEVICES (set by
# Slurm) without HIP_VISIBLE_DEVICES: all GPUs of the node, numbered from 0.
HIP_VISIBLE_DEVICES="$(seq -s, 0 $((SLURM_GPUS_ON_NODE - 1)))"
export HIP_VISIBLE_DEVICES

# Start vLLM's processes with spawn, not fork: importing torchvision can start
# the HIP runtime before vLLM forks, and a forked process cannot allocate GPU
# memory ("Allocation failed : Pinned Memory"). The prebuilt env already spawns.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Tensor parallel over the GPUs of one node, pipeline parallel over the nodes
# (vllm_batch.py defaults); this script runs on the first node of the job.
nodes="${SLURM_NNODES}"
master="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"

# Other nodes: vLLM workers only (--headless), stopped at the end of the job.
# Same options on every node: every node needs the same settings.
if (( nodes > 1 )); then
    srun --nodes=$((nodes - 1)) --ntasks=$((nodes - 1)) --relative=1 \
        --gpus-per-task="${SLURM_GPUS_ON_NODE}" --cpu-bind=none --mem-bind=none --label \
        python vllm_batch.py --headless --nnodes "${nodes}" --master-addr "${master}" "$@" &
    workers=$!
    trap 'kill "${workers}" 2>/dev/null || true; wait "${workers}" 2>/dev/null || true' EXIT
fi

# One Python process: vLLM starts one worker per GPU (no torchrun).
python vllm_batch.py --nnodes "${nodes}" --master-addr "${master}" "$@"
