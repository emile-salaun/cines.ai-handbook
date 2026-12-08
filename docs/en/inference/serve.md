# Serve a model with vLLM

**Goal:** run a vLLM server (OpenAI API) on all GPUs of one node, query it
from a client in the same job, and measure its latency and throughput.

**Before you start:** a login shell in the repository, after `source env.sh`
(see [Set up your environment](../getting-started/setup.md)); the model
downloaded once on a login node, as for
[Batch generation with vLLM](vllm.md):

```bash
hf download Qwen/Qwen2.5-32B-Instruct
```

A server keeps the model loaded and answers requests as they come: one
start-up for many users, scripts or tools. vLLM speaks the OpenAI API, so
any OpenAI client works with it. Here the server and its client run in the
same job, on the same node.

## Command

`inference/vllm_serve.sh` is built from the [template](../getting-started/templates.md)
`slurm/single_node.sh`. It starts `vllm serve` in the background, split
across all GPUs of the node, waits until it answers, then runs
`inference/vllm_client.py`: one request alone, then 512 requests with 64 in
flight at the same time, the prompts of [Transformers](transformers.md). The
server stops with the job.

=== "MI300A"

    ```bash
    sbatch inference/vllm_serve.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --gpus-per-node=8 inference/vllm_serve.sh
    ```

The server listens on `127.0.0.1`: only processes on its node reach it. It
has no password (`--api-key` adds one). `--generation-config vllm` keeps the
sampling defaults of vLLM, as in the batch step; without it, the server
applies the sampling recommended by the model (its `generation_config.json`),
which is what you want for a real service.

### In an interactive session

In a whole-node [interactive session](../getting-started/interactive.md),
start the server in the background, on the node:

=== "MI300A"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3 srun vllm serve Qwen/Qwen2.5-32B-Instruct \
        --served-model-name Qwen/Qwen2.5-32B-Instruct --tensor-parallel-size 4 \
        --dtype bfloat16 --load-format safetensors --max-model-len 4096 \
        --gpu-memory-utilization 0.8 --generation-config vllm \
        --host 127.0.0.1 --port 8000 &
    ```

=== "MI250X"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 srun vllm serve Qwen/Qwen2.5-32B-Instruct \
        --served-model-name Qwen/Qwen2.5-32B-Instruct --tensor-parallel-size 8 \
        --dtype bfloat16 --load-format safetensors --max-model-len 4096 \
        --gpu-memory-utilization 0.8 --generation-config vllm \
        --host 127.0.0.1 --port 8000 &
    ```

When `Application startup complete` appears, query it from the same node
(`--overlap`: the server step already holds the resources of the job):

```bash
srun --overlap python inference/vllm_client.py --concurrency 8
srun --overlap curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2.5-32B-Instruct", "max_tokens": 64,
         "messages": [{"role": "user", "content": "What is Adastra?"}]}'
```

Stop the server with `kill %1`. `HIP_VISIBLE_DEVICES` lists the GPUs of the
job, numbered from 0: vLLM imports Ray, which refuses the
`ROCR_VISIBLE_DEVICES` set by Slurm without it (`vllm_serve.sh` sets it).

Outputs are named after the job: in the same interactive session, a second
run overwrites the first one; give it another `--output-dir` to the client.

## What to look at

```text
[serve] server ready after <t> s
model=Qwen/Qwen2.5-32B-Instruct base_url=http://127.0.0.1:8000/v1 prompts=512 concurrency=64 max_new_tokens=128
single request: <t> s, <n> tokens
example: 'Explain what a GPU is in two sentences.' -> '<answer>'
load test: 512 requests, <n> tokens, <t> s
throughput: <n> tokens/s, <n> requests/s
latency per request: median <t> s, 90th percentile <t> s
answers: logs/generations/vllm_serve_<jobid>.jsonl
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
| `[serve] FAIL: the server stopped` | the error of `vllm serve` is just above it: same causes as in [Batch generation with vLLM](vllm.md#what-to-look-at) (model not downloaded, memory) |
| `RuntimeError: Please use HIP_VISIBLE_DEVICES instead of ROCR_VISIBLE_DEVICES` | `HIP_VISIBLE_DEVICES` not set: see the interactive commands |
| `[FAIL] no server at http://127.0.0.1:8000/v1` | server not ready yet (wait for `Application startup complete`), stopped, or the client runs on another node: `srun --overlap` |
| `address already in use` | another server on port 8000 of the node: `--port 8001` for the server and `--base-url http://127.0.0.1:8001/v1` for the client |
| job stopped at `--time` before `server ready` | first start compiles, and graph capture takes about 3 minutes on MI250X: rerun, or raise `--time` |
| `sbatch: error: Problem with your account on project <project>_mi300` | `env.sh` not sourced in this shell, or `ACCOUNT` not set: see [Set up your environment](../getting-started/setup.md) |

## Reference result

| Partition | Ready | 1 request | Throughput | Median latency | Job |
|---|---|---|---|---|---|
| MI300A (4 APUs) | 291 s | 0.67 s | 2353 tokens/s | 2.67 s | 00:05:34 |
| MI250X (8 GCDs) | 381 s | 1.15 s | 1424 tokens/s | 5.31 s | 00:07:11 |

Measured 2026-11-18, first start of the server (compilation included).
1 request: after the untimed first request. Throughput and latency: 512
requests, 64 in flight. Job: `Elapsed` of
`sacct -X -j <jobid> -o JobID,JobName,State,ExitCode,Elapsed`.

Ref: [vLLM, OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html),
[CINES AI venv](https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html#cines-ai-virtual-environments).