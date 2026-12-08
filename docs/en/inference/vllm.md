# Batch generation with vLLM

**Goal:** generate answers to a list of prompts with vLLM on all GPUs of one
node, with a model too large for one MI250X GCD, and measure the throughput.

**Before you start:** a login shell in the repository, after `source env.sh`
(see [Set up your environment](../getting-started/setup.md)); the model
downloaded once on a login node, about 65 GB in `$HF_HOME`
(see [Download a model](../data-models/models.md)):

```bash
hf download Qwen/Qwen2.5-32B-Instruct
```

If the download stops, run the same command again: it resumes.

vLLM comes with the prebuilt environment. To run it in a uv environment
instead (recent versions), build one once, as below.

??? note "vLLM in a uv environment (for now, until vLLM is in the handbook's `uv.lock`)"

    The packages of the uv environment these pages are tested with:

    | Package | Version | From |
    |---|---|---|
    | `torch`, `torchvision`, `torchaudio` | 2.14.0, 0.29.2, 2.11.0.3 (`+rocm10.1.0`) | AMD index |
    | ROCm SDK (`rocm[libraries,devel]`) | 10.1.0 | AMD index |
    | `vllm` | 0.29.0, compiled from source for this PyTorch | GitHub tag `v0.29.0` |
    | `runai-model-streamer` | 0.18.1 | PyPI |
    | `amdsmi` | the module of the ROCm SDK | a `.pth` file |

    On a login node, in a new environment made as in
    [Build your own environment](../appendices/own-env.md) (uv, Python 3.12,
    in `$WORKDIR`):

    ```bash
    uv venv --python 3.12 $WORKDIR/vllm-env
    source $WORKDIR/vllm-env/bin/activate
    AMD=https://stable.repo.amd.com/rocm/whl-next/
    uv pip install --extra-index-url "$AMD" \
        "torch[device-gfx942,device-gfx90a]==2.14.0+rocm10.1.0" \
        "torchvision[device-gfx942,device-gfx90a]==0.29.2+rocm10.1.0" \
        "torchaudio==2.11.0.3+rocm10.1.0" \
        "rocm[libraries,devel,device-gfx942,device-gfx90a]==10.1.0"   # (1)!
    ```

    1. `device-*`: the GPU code of MI300A and MI250X. Without it in
       `torchvision`, its import starts the GPU runtime for nothing.

    Then the `rocm-sdk init` and `export` lines of
    [Compile extensions](../appendices/own-env.md#compile-extensions)
    (`ROCM_PATH`, `PATH`, `LD_LIBRARY_PATH`, `PYTORCH_ROCM_ARCH`, `MAX_JOBS`, …),
    and:

    ```bash
    uv pip install "cmake>=3.26.1,<4" ninja "packaging>=24.2" \
        "setuptools>=77.0.3,<81" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel jinja2
    uv pip install --extra-index-url "$AMD" --no-build-isolation \
        "vllm @ git+https://github.com/vllm-project/vllm.git@v0.29.0"   # (1)!
    uv pip install "runai-model-streamer==0.18.1"
    python - <<'EOF'
    import pathlib, sysconfig, _rocm_sdk_core
    amdsmi = pathlib.Path(_rocm_sdk_core.__file__).resolve().parent / "share" / "amd_smi"
    pathlib.Path(sysconfig.get_path("purelib"), "rocm_amdsmi.pth").write_text(f"{amdsmi}\n")
    EOF
    ```

    1. Compiles vLLM for the PyTorch of the environment (the vLLM wheels are
       built for other PyTorch and ROCm versions): long, on the login node.
       `--no-build-isolation`: the build uses the PyTorch already installed.

    The `.pth` file makes the `amdsmi` module of the ROCm SDK importable:
    vLLM uses it to find the AMD GPUs. In `env.local.sh`:

    ```bash
    AI_ENV=uv
    AI_UV_VENV_PATH=$WORKDIR/vllm-env
    ```

    Check, after `source env.sh`, on one GPU (`RocmPlatform` expected):

    ```bash
    srun --constraint=MI300 --gpus-per-node=1 --time=00:05:00 python -c \
        "from vllm.platforms import current_platform as p; print(type(p).__name__)"
    ```

vLLM is built for throughput: it adds new prompts as soon as others finish,
instead of waiting for the longest answer of a batch. With **tensor
parallelism**, every layer of the model is split across the GPUs of the node:
the 32B model (65 GB in bf16) runs on 4 MI300A or on 8 MI250X GCDs, and the
rest of the memory holds the attention cache (KV cache).

## Command

`inference/vllm_batch.sh` is built from the [template](../getting-started/templates.md)
`slurm/single_node.sh`. It runs `inference/vllm_batch.py` once: vLLM starts
one worker per GPU itself, no `torchrun`. 512 prompts, up to 128 new tokens
each, the same prompts as [Transformers](transformers.md). The weights are
read with the Run:ai Model Streamer (`load_format="runai_streamer"`: several
safetensors files at once), and CUDA graph capture is off.

From the repository root, after `source env.sh`:

=== "MI300A"

    ```bash
    sbatch inference/vllm_batch.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --gpus-per-node=8 inference/vllm_batch.sh
    ```

Another model or other settings, in a whole-node
[interactive session](../getting-started/interactive.md):

=== "MI300A"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3 srun python inference/vllm_batch.py \
        --tensor-parallel-size 4 --model <repo_id> --prompts 1024
    ```

=== "MI250X"

    ```bash
    HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 srun python inference/vllm_batch.py \
        --tensor-parallel-size 8 --model <repo_id> --prompts 1024
    ```

The number of attention heads of the model (`num_attention_heads` in its
`config.json`) must be divisible by `--tensor-parallel-size`. Qwen2.5-32B has
40: 4 and 8 work. `HIP_VISIBLE_DEVICES` lists the GPUs of the job, numbered
from 0: vLLM imports Ray, which refuses the `ROCR_VISIBLE_DEVICES` set by
Slurm without it (`vllm_batch.sh` sets it). `python inference/vllm_batch.py
--help` lists the other settings.

Outputs are named after the job: in the same interactive session, a second
run overwrites the first one; give it another `--output-dir`.

### On several nodes

`--nodes` splits the model across all GPUs of the job:

```bash
sbatch --nodes=2 inference/vllm_batch.sh
```

`vllm_batch.py` runs on the first node; the other nodes run only vLLM
workers (`vllm_batch.py --headless`, which starts `vllm serve --headless`),
stopped at the end of the job. If the attention heads divide all GPUs of the
job, every layer is split across all of them (tensor parallel). If not, each
layer is split across the GPUs of one node, and each node holds a part of
the layers (**pipeline parallel**). Qwen2.5-32B, 40 heads: 2 MI300A nodes
give tensor parallel 8; 2 MI250X nodes give tensor parallel 8 × pipeline
parallel 2. `--tensor-parallel-size` and `--pipeline-parallel-size` choose
them yourself. Splitting a model across nodes sends data over the network:
use it for a model too large for one node.

## What to look at

```text
model=Qwen/Qwen2.5-32B-Instruct tensor_parallel_size=4 pipeline_parallel_size=1 nnodes=1 prompts=512 max_new_tokens=128
load: <t> s
example: 'Explain what a GPU is in two sentences.' -> '<answer>'
generation: 512 prompts, <n> tokens, <t> s
throughput: <n> tokens/s, <n> prompts/s
answers: logs/generations/vllm_batch_<jobid>.jsonl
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
| `LocalEntryNotFoundError`, or an error about missing files in offline mode | model not downloaded: `hf download Qwen/Qwen2.5-32B-Instruct` on a login node |
| `must be divisible by tensor parallel size` | `--tensor-parallel-size` does not divide the number of attention heads: a smaller size with `--pipeline-parallel-size` for the rest of the GPUs, or another model |
| `out of memory` during `load` | model too large for the GPUs of the node; on MI250X, 8 GCDs × 64 GB |
| error about the KV cache (not enough memory for `max_model_len`) | lower `--max-model-len`, or raise `--gpu-memory-utilization` (0.8 by default) |
| start-up stuck, or job stopped at `--time` before `load:` | first run compiles: rerun to use the cache; to rule compilation out, add `--enforce-eager` (no compilation, slower generation) |
| `RuntimeError: Please use HIP_VISIBLE_DEVICES instead of ROCR_VISIBLE_DEVICES` | `HIP_VISIBLE_DEVICES` not set: see the commands above |
| `No module named 'runai_model_streamer'` | the Run:ai Model Streamer is not installed: see the [Requirements](index.md#requirements) |
| several nodes: start-up stuck, no `load:` line | a worker node failed: read its lines (`1:`, …) in the log; the job stops at `--time` |
| `No module named 'vllm'` | uv environment without vLLM: build one (see **Before you start:**), or use the prebuilt environment |
| `RuntimeError: Device string must not be empty` | vLLM found no AMD GPU: a CUDA build of vLLM, or `amdsmi` not importable (the `.pth` step of **Before you start:**) |
| `NCCL error: unhandled cuda error` at start-up (with `AMD_LOG_LEVEL=1`: `Allocation failed : Pinned Memory`) | vLLM forked its processes after the HIP runtime started: `export VLLM_WORKER_MULTIPROC_METHOD=spawn` (set by the `.sh` scripts) |
| `sbatch: error: Problem with your account on project <project>_mi300` | `env.sh` not sourced in this shell, or `ACCOUNT` not set: see [Set up your environment](../getting-started/setup.md) |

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