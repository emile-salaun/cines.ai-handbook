#!/bin/bash
# inference/vllm_serve.sh - Ready-to-run job: a vLLM server (OpenAI API) on all GPUs of
# one node, Qwen/Qwen2.5-32B-Instruct, queried by inference/vllm_client.py in the same job.
# Before: hf download Qwen/Qwen2.5-32B-Instruct   (login node, about 65 GB)
# Usage: sbatch inference/vllm_serve.sh
#        sbatch --constraint=MI250 --gpus-per-node=8 inference/vllm_serve.sh   # MI250X
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html
#SBATCH --account=<project>
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=vllm_serve
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
source env.sh

cores="$(lscpu --parse=CORE | grep -v '^#' | sort -u | wc -l)"
export OMP_NUM_THREADS=$((cores / SLURM_GPUS_ON_NODE))

# Ray, imported by vLLM even when unused, refuses ROCR_VISIBLE_DEVICES (set by
# Slurm) without HIP_VISIBLE_DEVICES: all GPUs of the job, numbered from 0.
HIP_VISIBLE_DEVICES="$(seq -s, 0 $((SLURM_GPUS_ON_NODE - 1)))"
export HIP_VISIBLE_DEVICES

# Start vLLM's processes with spawn, not fork: importing torchvision can start
# the HIP runtime before vLLM forks, and a forked process cannot allocate GPU
# memory ("Allocation failed : Pinned Memory"). The prebuilt env already spawns.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

model="Qwen/Qwen2.5-32B-Instruct"
port=8000

# The server, in the background. 127.0.0.1: reachable from this node only
# (the server has no password). --generation-config vllm: vLLM's sampling
# defaults, as vllm_batch.py, not those of the model's generation_config.json.
SECONDS=0
vllm serve "${model}" --served-model-name "${model}" \
    --tensor-parallel-size "${SLURM_GPUS_ON_NODE}" \
    --dtype bfloat16 --load-format safetensors \
    --max-model-len 4096 --gpu-memory-utilization 0.8 --generation-config vllm \
    --host 127.0.0.1 --port "${port}" --disable-uvicorn-access-log &
server=$!
trap 'kill "${server}" 2>/dev/null; wait "${server}" 2>/dev/null || true' EXIT

# Wait until it answers: several minutes (weights, compilation, graph capture).
until curl -sf "http://127.0.0.1:${port}/health" >/dev/null; do
    if ! kill -0 "${server}" 2>/dev/null; then
        echo "[serve] FAIL: the server stopped: see its error above" >&2
        exit 1
    fi
    sleep 10
done
echo "[serve] server ready after ${SECONDS} s"

python inference/vllm_client.py --base-url "http://127.0.0.1:${port}/v1"