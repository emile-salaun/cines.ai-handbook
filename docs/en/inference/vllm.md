# Batch generation with vLLM

**Goal:** generate answers to a list of prompts with vLLM on all GPUs of a
node, with a model too large for one MI250X GCD, and measure the throughput.

vLLM is built for throughput: it adds new prompts as soon as others finish,
instead of waiting for the longest answer of a batch. With **tensor
parallelism**, every layer of the model is split across the GPUs of the node:
the 32B model (65 GB in bf16) runs on 4 MI300A or on 8 MI250X GCDs, and the
rest of the memory holds the attention cache (KV cache).

The example is two files, in `inference/`. They need nothing else from the
handbook: copy them into your own project and adapt them.

??? example "`vllm_batch.sh`: the job script"

    ```bash
    --8<-- "inference/vllm_batch.sh"
    ```

??? example "`vllm_batch.py`: the Python script"

    ```python
    --8<-- "inference/vllm_batch.py"
    ```

## Setup

### Files and Python environment

--8<-- "docs/includes/environment.md"

### Run:ai Model Streamer

The steps read the weights with the Run:ai Model Streamer. If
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

In `vllm_batch.sh`, replace `<project>` with your project (`myproject -l`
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
    sbatch vllm_batch.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --gpus-per-node=8 vllm_batch.sh
    ```

By default: 512 prompts, up to 128 new tokens each, tensor parallel over the
GPUs of one node. Options after the script name go to `vllm_batch.py` (and to
the other nodes, on several nodes):

```bash
sbatch vllm_batch.sh --model <repo_id> --prompts 1024
```

Your own prompts: replace the `PROMPTS` list of `vllm_batch.py`. The number
of attention heads of the model must be divisible by
`--tensor-parallel-size` (Qwen2.5-32B: 40, so 4 and 8 work); lower it, with
`--pipeline-parallel-size` for the rest of the GPUs, for another model.

### On several nodes

```bash
sbatch --nodes=2 vllm_batch.sh
```

`vllm_batch.py` runs on the first node; the other nodes run only vLLM
workers (`vllm_batch.py --headless`, which starts `vllm serve --headless`),
stopped at the end of the job. Tensor parallel stays within one node and
pipeline parallel splits the layers across the nodes: 2 MI300A nodes give
tensor parallel 4 × pipeline parallel 2; 2 MI250X nodes give tensor parallel
8 × pipeline parallel 2. Splitting a model across nodes sends data over the
network: use it for a model too large for one node. Pipeline parallel has
not been measured on Adastra yet.

## What to look at

In `vllm_batch_<jobid>.out`, next to the scripts:

```text
model=Qwen/Qwen2.5-32B-Instruct tensor_parallel_size=4 pipeline_parallel_size=1 nnodes=1 prompts=512 max_new_tokens=128
load: <t> s
example: 'Explain what a GPU is in two sentences.' -> '<answer>'
generation: 512 prompts, <n> tokens, <t> s
throughput: <n> tokens/s, <n> prompts/s
answers: vllm_batch_<jobid>.jsonl
```

- vLLM prints its own `INFO` lines between these ones, and warnings at the
  end (`TCPStore … Broken pipe`, `leaked semaphore`) while its processes
  stop: harmless.
- `load`: process start, weights, compilation. The first run fills the
  compile cache in `$SCRATCHDIR` (`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`):
  the next runs skip the compilation (about 40 s). No CUDA graph capture
  (`cudagraph_mode` `NONE`): a shorter start-up, about 3 minutes less on
  MI250X; the generation launches more kernels from the CPU.
- On several nodes, the lines of the other nodes start with `1:`, `2:`, …
  (`srun --label`).
- `throughput`: generated tokens per second, start-up excluded. Compare it
  with Transformers on the same model in the reference table.
- `answers`: one line per prompt, `{"prompt": ..., "answer": ...}`.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `<project>` not replaced: see [Slurm project](#slurm-project) |
| `activate.poverlay: No such file or directory` | environment not created, or in another directory: see [Files and Python environment](#files-and-python-environment) |
| `can't open file '…/vllm_batch.py'` | job submitted from another directory: submit it from the directory of the two files |
| `LocalEntryNotFoundError`, or an error about missing files in offline mode | model not downloaded: `hf download Qwen/Qwen2.5-32B-Instruct` on a login node |
| `must be divisible by tensor parallel size` | `--tensor-parallel-size` does not divide the number of attention heads: lower it, with `--pipeline-parallel-size` for the rest of the GPUs, or another model |
| `out of memory` during `load` | model too large for the GPUs of the node; on MI250X, 8 GCDs × 64 GB |
| error about the KV cache (not enough memory for `max_model_len`) | lower `--max-model-len`, or raise `--gpu-memory-utilization` (0.8 by default) |
| start-up stuck, or job stopped at `--time` before `load:` | first run compiles: rerun to use the cache; to rule compilation out, add `--enforce-eager` (no compilation, slower generation) |
| `No module named 'runai_model_streamer'` | the Run:ai Model Streamer is not installed: see [Run:ai Model Streamer](#runai-model-streamer) |
| `No module named 'vllm'` | uv environment without vLLM: [Build vLLM in a uv environment](../appendix/vllm-uv.md), or use the prebuilt environment |
| `RuntimeError: Device string must not be empty` | vLLM found no AMD GPU: a CUDA build of vLLM, or `amdsmi` not importable: see [Build vLLM in a uv environment](../appendix/vllm-uv.md#pitfalls) |
| `NCCL error: unhandled cuda error` at start-up (with `AMD_LOG_LEVEL=1`: `Allocation failed : Pinned Memory`) | vLLM forked its processes after the HIP runtime started: `export VLLM_WORKER_MULTIPROC_METHOD=spawn` (set by the `.sh` scripts) |
| several nodes: start-up stuck, no `load:` line | a worker node failed: read its lines (`1:`, …) in the log; the job stops at `--time` |

## Reference result

| Partition | Run | GPUs | Load (first run / next) | Throughput | Status |
|---|---|---|---|---|---|
| MI300A | vLLM, `vllm_batch.sh` | 4 APUs | — | — | to be measured |
| MI300A | vLLM, `vllm_batch.sh`, 2 nodes | 8 APUs | — | — | to be measured |
| MI250X | vLLM, `vllm_batch.sh` | 8 GCDs | — | — | to be measured |
| MI300A | Transformers, `generate_hf.py --model Qwen/Qwen2.5-32B-Instruct` | 1 APU | 645 s | 254 tokens/s | measured 2026-11-18 |

The Transformers row runs 64 prompts in batches of 16 on one APU; vLLM runs
512 prompts at once on the whole node: the gap comes from both. Its load
reads the 61 GB of weights in one process; vLLM reads them in parallel.
The 32B model does not fit on one MI250X GCD: no Transformers row there.

Ref: [vLLM, offline inference](https://docs.vllm.ai/en/latest/serving/offline_inference.html),
[vLLM, Run:ai Model Streamer](https://docs.vllm.ai/en/latest/models/extensions/runai_model_streamer.html),
[vLLM, multi-node with multiprocessing](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html),
[CINES AI venv](https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html#cines-ai-virtual-environments).
