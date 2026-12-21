# Batch generation with Transformers

**Goal:** generate answers to a list of prompts with Transformers on one GPU,
and measure the throughput.

Transformers runs any model of the Hub with a few lines of Python: the
simplest way to test a model, compute outputs for an evaluation, or check a
checkpoint after training. For large amounts of text, [vLLM](vllm.md) is
faster.

The example is two files, in `inference/`. They need nothing else from the
handbook: copy them into your own project and adapt them.

??? example "`generate_hf.sh`: the job script"

    ```bash
    --8<-- "inference/generate_hf.sh"
    ```

??? example "`generate_hf.py`: the Python script"

    ```python
    --8<-- "inference/generate_hf.py"
    ```

## Setup

### Files and Python environment

--8<-- "docs/includes/environment.md"

### Model

Compute nodes have no internet access: download the model first, on a login
node (about 1 GB).

```bash
export HF_HOME=$WORKDIR/hf      # (1)!
hf download Qwen/Qwen2.5-0.5B-Instruct
```

1. Where Hugging Face stores the models; the default is in `$HOME`, which is
   too small. The job script uses the same directory: if you change it,
   `export` it in the shell where you run `sbatch` too.

### Slurm project

In `generate_hf.sh`, replace `<project>` with your project (`myproject -l`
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
    sbatch generate_hf.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 generate_hf.sh
    ```

By default: 64 prompts, 16 per batch, up to 128 new tokens each. Options
after the script name go to `generate_hf.py`:

```bash
sbatch generate_hf.sh --model <repo_id> --batch-size 32 --max-new-tokens 256
```

Your own prompts: replace the `PROMPTS` list of `generate_hf.py`.

## What to look at

In `generate_hf_<jobid>.out`, next to the scripts:

```text
model=Qwen/Qwen2.5-0.5B-Instruct prompts=64 batch_size=16 max_new_tokens=128 device=cuda
load: <t> s
example: 'Explain what a GPU is in two sentences.' -> '<answer>'
generation: 64 prompts, <n> tokens, <t> s
throughput: <n> tokens/s, <n> prompts/s
answers: generate_hf_<jobid>.jsonl
```

- `throughput`: generated tokens per second, model loading excluded.
- `answers`: one line per prompt, `{"prompt": ..., "answer": ...}`.
- A larger `--batch-size` raises the throughput until the GPU is full; a
  batch waits for its longest answer.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `<project>` not replaced: see [Slurm project](#slurm-project) |
| `activate.poverlay: No such file or directory` | environment not created, or in another directory: see [Files and Python environment](#files-and-python-environment) |
| `can't open file '…/generate_hf.py'` | job submitted from another directory: submit it from the directory of the two files |
| `LocalEntryNotFoundError`, then `We couldn't connect to 'https://huggingface.co'` | model not in `HF_HOME`: see [Model](#model) |
| `out of memory` | batch or model too large for the GPU: lower `--batch-size`; on MI250X, a GCD has 64 GB |

## Reference result

| Partition | Model | Load | Throughput | Status |
|---|---|---|---|---|
| MI300A | Qwen2.5-0.5B-Instruct | 12.7 s | 663 tokens/s | measured 2026-12-04 |
| MI250X | Qwen2.5-0.5B-Instruct | 13.4 s | 501 tokens/s | measured 2026-12-04 |

Prebuilt environment. With a model this small, the time goes into Python
and kernel launches more than into the GPU: the two partitions are close.

More: [storage and partitions](../getting-started/adastra.md),
[interactive session](../getting-started/interactive.md),
[gated models](../data-models/models.md),
[your own environment](../appendix/own-env.md).