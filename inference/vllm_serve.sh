#!/bin/bash
# vllm_serve.sh - A vLLM server (OpenAI API) on all GPUs of the job
# (tensor parallel within a node, pipeline parallel across nodes),
# Qwen/Qwen2.5-32B-Instruct, queried by vllm_client.py in the same job.
# Needs vllm_client.py in the same directory, where you submit it.
# Before: hf download Qwen/Qwen2.5-32B-Instruct   (login node, about 65 GB)
# Usage: sbatch vllm_serve.sh [options of vllm_client.py]
#        sbatch --constraint=MI250 --gpus-per-node=8 vllm_serve.sh   # MI250X
#        sbatch --nodes=2 vllm_serve.sh   # 2 nodes: tensor parallel 4 x pipeline parallel 2 (MI300A)
# Ref: https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html
#SBATCH --account=<project>           # EDIT: your project (myproject -l)
#SBATCH --constraint=MI300
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=vllm_serve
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

model="Qwen/Qwen2.5-32B-Instruct"   # EDIT: the model to serve
port=8000

# Tensor parallel over the GPUs of one node, pipeline parallel over the nodes.
nodes="${SLURM_NNODES}"
master="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
echo "[serve] tensor parallel ${SLURM_GPUS_ON_NODE}, pipeline parallel ${nodes}"

# Same settings as vllm_batch.py, on every node. runai_streamer: reads the
# safetensors files with several threads (safetensors only, no pickle).
# cudagraph_mode NONE: no CUDA graph capture. --generation-config vllm: vLLM's
# sampling defaults, not those of the model's generation_config.json.
settings=(
    --tensor-parallel-size "${SLURM_GPUS_ON_NODE}" --pipeline-parallel-size "${nodes}"
    --dtype bfloat16 --load-format runai_streamer
    --max-model-len 4096 --gpu-memory-utilization 0.8 --generation-config vllm
    --compilation-config '{"cudagraph_mode": "NONE"}'
    --nnodes "${nodes}" --master-addr "${master}"
)

SECONDS=0
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait "${pids[@]}" 2>/dev/null || true' EXIT

# Other nodes: vLLM workers only (--headless), node rank 1, 2, ...
if (( nodes > 1 )); then
    # shellcheck disable=SC2016  # $@ and SLURM_PROCID expand in each task
    srun --nodes=$((nodes - 1)) --ntasks=$((nodes - 1)) --relative=1 \
        --gpus-per-task="${SLURM_GPUS_ON_NODE}" --cpu-bind=none --mem-bind=none --label \
        bash -c 'exec vllm serve "$@" --node-rank $((SLURM_PROCID + 1)) --headless' \
        _ "${model}" "${settings[@]}" &
    pids+=($!)
fi

# The server, in the background. 127.0.0.1: reachable from this node only
# (the server has no password).
vllm serve "${model}" "${settings[@]}" --node-rank 0 --served-model-name "${model}" \
    --host 127.0.0.1 --port "${port}" --disable-uvicorn-access-log &
pids+=($!)

# Wait until it answers: several minutes (weights, compilation).
until curl -sf "http://127.0.0.1:${port}/health" >/dev/null; do
    for pid in "${pids[@]}"; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "[serve] FAIL: the server stopped: see its error above" >&2
            exit 1
        fi
    done
    sleep 10
done
echo "[serve] server ready after ${SECONDS} s"

# Options after the script name go to the client (vllm_client.py).
python vllm_client.py --base-url "http://127.0.0.1:${port}/v1" "$@"
