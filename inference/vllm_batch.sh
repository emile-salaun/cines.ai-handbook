#!/bin/bash
# inference/vllm_batch.sh - Ready-to-run job: batch generation with vLLM on all GPUs
# of the job (tensor parallel), Qwen/Qwen2.5-32B-Instruct.
# Before: hf download Qwen/Qwen2.5-32B-Instruct   (login node, about 65 GB)
# Usage: sbatch inference/vllm_batch.sh
#        sbatch --constraint=MI250 --gpus-per-node=8 inference/vllm_batch.sh   # MI250X
#        sbatch --nodes=2 inference/vllm_batch.sh   # 2 MI300A nodes: 8 APUs
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html
#SBATCH --account=<project>
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=vllm_batch
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source env.sh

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

# All GPUs of the job (tensor and pipeline parallel sizes: vllm_batch.py);
# this script runs on the first node of the job.
nodes="${SLURM_NNODES}"
master="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"

# Other nodes: vLLM workers only (--headless), stopped at the end of the job.
if (( nodes > 1 )); then
    srun --nodes=$((nodes - 1)) --ntasks=$((nodes - 1)) --relative=1 \
        --gpus-per-task="${SLURM_GPUS_ON_NODE}" --cpu-bind=none --mem-bind=none --label \
        python inference/vllm_batch.py --headless --nnodes "${nodes}" --master-addr "${master}" &
    workers=$!
    trap 'kill "${workers}" 2>/dev/null || true; wait "${workers}" 2>/dev/null || true' EXIT
fi

# One Python process: vLLM starts one worker per GPU (no torchrun).
python inference/vllm_batch.py --nnodes "${nodes}" --master-addr "${master}"