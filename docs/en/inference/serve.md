# Serve a model with vLLM

**Goal:** run a vLLM server (OpenAI API) on all GPUs of a node, query it
from a client in the same job, and measure its latency and throughput.

A server keeps the model loaded and answers requests as they come: one
start-up for many users, scripts or tools. vLLM speaks the OpenAI API, so
any OpenAI client works with it. Here the server and its client run in the
same job, on the same node.

The example is two files, in `inference/`. They need nothing else from the
handbook: copy them into your own project and adapt them.

??? example "`vllm_serve.sh`: the job script"

    ```bash
    --8<-- "inference/vllm_serve.sh"
    ```

??? example "`vllm_client.py`: the client"

    ```python
    --8<-- "inference/vllm_client.py"
    ```

## Setup

### Files and Python environment

--8<-- "docs/includes/environment.md"

### Run:ai Model Streamer

The server reads the weights with the Run:ai Model Streamer. If
`python -c "import runai_model_streamer"` fails, install it once into your
copy of the prebuilt environment, on a login node, after the activation
above:

```bash
python -m pip install runai-model-streamer
```

### Model

Compute nodes have no internet access: download the model first, on a login
node (about 65 GB). If the download stops, run the same command again: it
resumes.

```bash
export HF_HOME=$WORKDIR/hf      # (1)!
hf download Qwen/Qwen2.5-32B-Instruct
```

1. Where Hugging Face stores the models; the default is in `$HOME`, which is
   too small. The job script uses the same directory: if you change it,
   `export` it in the shell where you run `sbatch` too.

### Slurm project

In `vllm_serve.sh`, replace `<project>` with your project (`myproject -l`
lists them).

To set it once for all your jobs instead, add
`export SBATCH_ACCOUNT=<project>` to your `~/.bashrc`: it replaces the
`--account` line of the job scripts.

## Command

Submit from the directory of the two files:

```bash
cd $WORKDIR/cines.ai-handbook/inference
```

=== "MI300A"

    ```bash
    sbatch vllm_serve.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --gpus-per-node=8 vllm_serve.sh
    ```

`vllm_serve.sh` starts `vllm serve` in the background, split across all GPUs
of the job with the settings of the batch step (Run:ai Model Streamer, no
CUDA graph capture), waits until it answers, then runs `vllm_client.py`: one
request alone, then 512 requests with 64 in flight at the same time, the
prompts of [Transformers](transformers.md). The server stops with the job.
Options after the script name go to the client (`--prompts`, `--concurrency`,
`--max-new-tokens`, `--output-dir`); the served model is set in the script,
on the `model=` line:

```bash
sbatch vllm_serve.sh --concurrency 16 --prompts 128
```

```bash
sbatch --nodes=2 vllm_serve.sh
```

splits the model across 2 nodes, as in [batch generation](vllm.md#on-several-nodes):
tensor parallel within one node, pipeline parallel across the nodes (2
MI300A nodes: tensor parallel 4 × pipeline parallel 2). The server runs on
the first node, the other nodes run vLLM workers only (`--headless`).

The server listens on `127.0.0.1`: only processes on its node reach it. It
has no password (`--api-key` adds one). `--generation-config vllm` keeps the
sampling defaults of vLLM, as in the batch step; without it, the server
applies the sampling recommended by the model (its `generation_config.json`),
which is what you want for a real service.

### In an interactive session

In a whole-node [interactive session](../getting-started/interactive.md),
first type the export lines the job script sets, in the `salloc` shell:

```bash
export HF_HOME=$WORKDIR/hf HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=${SCRATCHDIR}/.vllm_cache TRITON_CACHE_DIR=${SCRATCHDIR}/.triton_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

Then start the server in the background, on the node:

=== "MI300A"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3 srun vllm serve Qwen/Qwen2.5-32B-Instruct \
        --served-model-name Qwen/Qwen2.5-32B-Instruct --tensor-parallel-size 4 \
        --dtype bfloat16 --load-format runai_streamer --max-model-len 4096 \
        --gpu-memory-utilization 0.8 --generation-config vllm \
        --compilation-config '{"cudagraph_mode": "NONE"}' \
        --host 127.0.0.1 --port 8000 &
    ```

=== "MI250X"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 srun vllm serve Qwen/Qwen2.5-32B-Instruct \
        --served-model-name Qwen/Qwen2.5-32B-Instruct --tensor-parallel-size 8 \
        --dtype bfloat16 --load-format runai_streamer --max-model-len 4096 \
        --gpu-memory-utilization 0.8 --generation-config vllm \
        --compilation-config '{"cudagraph_mode": "NONE"}' \
        --host 127.0.0.1 --port 8000 &
    ```

When `Application startup complete` appears, query it from the same node
(`--overlap`: the server step already holds the resources of the job):

```bash
srun --overlap python vllm_client.py --concurrency 8
srun --overlap curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2.5-32B-Instruct", "max_tokens": 64,
         "messages": [{"role": "user", "content": "What is Adastra?"}]}'
```

Stop the server with `kill %1`. `HIP_VISIBLE_DEVICES` lists the GPUs of the
job, numbered from 0: vLLM imports Ray, which refuses the
`ROCR_VISIBLE_DEVICES` set by Slurm without it (`vllm_serve.sh` sets it).

## What to look at

In `vllm_serve_<jobid>.out`, next to the scripts:

```text
[serve] tensor parallel 4, pipeline parallel 1
[serve] server ready after <t> s
model=Qwen/Qwen2.5-32B-Instruct base_url=http://127.0.0.1:8000/v1 prompts=512 concurrency=64 max_new_tokens=128
single request: <t> s, <n> tokens
example: 'Explain what a GPU is in two sentences.' -> '<answer>'
load test: 512 requests, <n> tokens, <t> s
throughput: <n> tokens/s, <n> requests/s
latency per request: median <t> s, 90th percentile <t> s
answers: vllm_serve_<jobid>.jsonl
```

- The server log comes first: the same start-up as
  [Batch generation with vLLM](vllm.md). The first `vllm serve` compiles once
  more, even after the batch step: the server uses other batch sizes, so
  other entries of the compile cache.
- `single request`: what one user waits for a full answer, after one
  untimed request (the first request after start-up is slower).
- `throughput`: with 64 requests in flight, below the
  [batch](vllm.md) figure, where vLLM sees all 512 prompts at once.
  `--concurrency` sets the number in flight: more raises the throughput and
  the latency of each request.
- `latency per request`: the median, and the latency 90 % of the requests
  stay under.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `<project>` not replaced: see [Slurm project](#slurm-project) |
| `activate.poverlay: No such file or directory` | environment not created, or in another directory: see [Files and Python environment](#files-and-python-environment) |
| `can't open file '…/vllm_client.py'` | job submitted from another directory: submit it from the directory of the two files |
| `[serve] FAIL: the server stopped` | the error of `vllm serve` is just above it: same causes as in [Batch generation with vLLM](vllm.md#what-to-look-at) (model not downloaded, memory) |
| `RuntimeError: Please use HIP_VISIBLE_DEVICES instead of ROCR_VISIBLE_DEVICES` | `HIP_VISIBLE_DEVICES` not set: see the interactive commands |
| `[FAIL] no server at http://127.0.0.1:8000/v1` | server not ready yet (wait for `Application startup complete`), stopped, or the client runs on another node: `srun --overlap` |
| `address already in use` | another server on port 8000 of the node: `--port 8001` for the server and `--base-url http://127.0.0.1:8001/v1` for the client |
| job stopped at `--time` before `server ready` | first start compiles: rerun, or raise `--time`; on several nodes, a worker node may have failed: read its lines (`1:`, …) |

## Reference result

| Partition | Ready | 1 request | Throughput | Median latency | Job |
|---|---|---|---|---|---|
| MI300A (4 APUs) | — | — | — | — | to be measured |
| MI300A (2 × 4 APUs) | — | — | — | — | to be measured |
| MI250X (8 GCDs) | — | — | — | — | to be measured |

Ready: first start of the server (compilation included).
1 request: after the untimed first request. Throughput and latency: 512
requests, 64 in flight. Job: `Elapsed` of
`sacct -X -j <jobid> -o JobID,JobName,State,ExitCode,Elapsed`.

Ref: [vLLM, OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html),
[CINES AI venv](https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html#cines-ai-virtual-environments).
