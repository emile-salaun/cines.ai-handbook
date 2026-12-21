# Fine-tune on one GPU

**Goal:** fine-tune a language model on a text dataset on one GPU, in bf16
mixed precision, and save the result.

`training/train.py` is a plain PyTorch training loop, with no framework
around it: forward, backward, optimizer step. The next steps of this chapter
reuse it on all GPUs of a node.

**bf16 mixed precision.** The weights and the optimizer state stay in fp32;
`torch.autocast` runs the matrix products in bf16, which the GPUs compute
much faster, and stores fewer bytes of activations. bf16 has the same
exponent range as fp32, so unlike fp16 it needs no `GradScaler`.

The example is two files, in `training/`. They need nothing else from the
handbook: copy them into your own project and adapt them.

??? example "`train.sh`: the job script"

    ```bash
    --8<-- "training/train.sh"
    ```

??? example "`train.py`: the Python script"

    ```python
    --8<-- "training/train.py"
    ```

## Setup

### Files and Python environment

--8<-- "docs/includes/environment.md"

### Model and dataset

Compute nodes have no internet access: download the model and the dataset
first, on a login node.

```bash
export HF_HOME=$WORKDIR/hf      # (1)!
hf download Qwen/Qwen2.5-0.5B
hf download Salesforce/wikitext --repo-type dataset --local-dir $WORKDIR/datasets/wikitext
```

1. Where Hugging Face stores the models; the default is in `$HOME`, which is
   too small. The job script uses the same directory: if you change it,
   `export` it in the shell where you run `sbatch` too.

The dataset is a plain directory, `$WORKDIR/datasets/wikitext`, with a
`train` and a `validation` split. If a download stops, run the same command
again: it resumes.

### Slurm project

In `train.sh`, replace `<project>` with your project (`myproject -l` lists
them).

To set it once for all your jobs instead, add
`export SBATCH_ACCOUNT=<project>` to your `~/.bashrc`: it replaces the
`--account` line of the job scripts.

## Command

Submit from the directory of the two files:

```bash
cd $WORKDIR/cines.ai-handbook/training
```

=== "MI300A"

    ```bash
    sbatch train.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 train.sh
    ```

By default: `Qwen/Qwen2.5-0.5B` on wikitext-2, 200 steps of 8 sequences of
1024 tokens. Options after the script name go to `train.py`:

```bash
sbatch train.sh --max-steps 50 --batch-size 4 --seq-len 2048
```

Your own data: `--dataset <dir>` loads a dataset directory by path (see
[Get a dataset](../data-models/datasets.md)), with `--config <name>` if it
has configurations and `--column <name>` for its text column. It needs a
`train` and a `validation` split. The rows are joined end to end, as lines of
one text: if each row is a separate document, end each one with the end token
of the tokenizer.

## What to look at

In `train_<jobid>.out`, next to the scripts:

```text
model=Qwen/Qwen2.5-0.5B params=494M steps=200 batch_size=8 seq_len=1024 device=cuda
data: <n> train, <n> validation blocks of 1024 tokens
load: <t> s
validation loss before: <x.xxx>
step 20/200 | loss <x.xxx> | lr <x.xe-05> | <n> tokens/s
...
step 200/200 | loss <x.xxx> | lr 2.0e-06 | <n> tokens/s
validation loss after: <x.xxx>
training: 200 steps, 1638400 tokens, <t> s
throughput: <n> tokens/s (steps 6-200)
memory: <x.x> GiB peak
checkpoint: train_<jobid>/
```

- `validation loss`: measured on the same 20 batches before and after
  training. It must go down; the loss of each `step` line moves from batch
  to batch.
- `throughput`: tokens processed per second, without the first 5 steps (GPU
  kernels chosen at first use).
- `memory`: peak GPU memory. The model takes 16 bytes per parameter (fp32
  weights, gradients and two AdamW states): 8 GB here. The rest is
  activations, which grow with `--batch-size` × `--seq-len`; the largest are
  the output scores over the 152k-token vocabulary.
- `checkpoint`: the final model in bf16, with its tokenizer, in
  `train_<jobid>/` next to the scripts (in your project quota). Load it like
  a model of the Hub, by its path, with
  [Batch generation with Transformers](../inference/transformers.md).

  A base model trained on raw text continues the text in the style of the
  dataset: it does not follow instructions like an `-Instruct` model.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `<project>` not replaced: see [Slurm project](#slurm-project) |
| `activate.poverlay: No such file or directory` | environment not created, or in another directory: see [Files and Python environment](#files-and-python-environment) |
| `can't open file '…/train.py'` | job submitted from another directory: submit it from the directory of the two files |
| `LocalEntryNotFoundError` | model not downloaded: `hf download Qwen/Qwen2.5-0.5B` on a login node |
| `FileNotFoundError` on the dataset | dataset not downloaded, or wrong `--dataset` path: see [Model and dataset](#model-and-dataset) |
| `[FAIL] dataset: no column 'text'` | your dataset names its text column differently: `--column <name>` |
| `out of memory` | lower `--batch-size` or `--seq-len`; on MI250X, a GCD has 64 GB |

## Reference result

| Partition | Load | Throughput | Peak memory | Validation loss | Elapsed |
|---|---|---|---|---|---|
| MI300A | 6.6 s | 36402 tokens/s | 32.8 GiB | 2.683 → 2.500 | 00:01:53 |
| MI250X | 4.5 s | 14253 tokens/s | 32.6 GiB | 2.683 → 2.500 | 00:02:55 |

uv environment (torch 2.14.0+rocm10.1.0), measured 2026-12-04. The training loop itself took
47 s on MI300A and 116 s on MI250X (one GCD). Elapsed:
`sacct -X -j <jobid> -o Elapsed`.

Ref: [PyTorch, automatic mixed precision](https://pytorch.org/docs/stable/amp.html)
