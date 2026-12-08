# Fine-tune on one GPU

**Goal:** fine-tune a language model on a text dataset on one GPU, in bf16
mixed precision, and save the result.

**Before you start:** a login shell in the repository, after `source env.sh`
(see [Set up your environment](../getting-started/setup.md)); the model and
the dataset of the examples downloaded by `bash setup/download_assets.sh`
(see [Download a model](../data-models/models.md) and
[Get a dataset](../data-models/datasets.md)).

`training/train.py` is a plain PyTorch training loop, with no framework
around it: forward, backward, optimizer step. The next steps of this chapter
reuse it on all GPUs of a node.

**bf16 mixed precision.** The weights and the optimizer state stay in fp32;
`torch.autocast` runs the matrix products in bf16, which the GPUs compute
much faster, and stores fewer bytes of activations. bf16 has the same
exponent range as fp32, so unlike fp16 it needs no `GradScaler`.

## Command

`training/train.sh` is built from the [template](../getting-started/templates.md)
`slurm/single_gpu.sh`. It runs `training/train.py`: `Qwen/Qwen2.5-0.5B` on
wikitext-2, 200 steps of 8 sequences of 1024 tokens.

=== "MI300A"

    ```bash
    sbatch training/train.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 training/train.sh
    ```

Other settings, in an [interactive session](../getting-started/interactive.md):

```bash
srun python training/train.py --max-steps 50 --batch-size 4 --seq-len 2048
```

The checkpoint is named after the job: in the same interactive session, a
second run overwrites the first one; give it another `--output-dir`.

Your own data: `--dataset <dir>` loads a dataset directory by path (see
[Get a dataset](../data-models/datasets.md)), with `--config <name>` if it
has configurations and `--column <name>` for its text column. It needs a
`train` and a `validation` split. The rows are joined end to end, as lines of
one text: if each row is a separate document, end each one with the end token
of the tokenizer.

## What to look at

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
checkpoint: logs/checkpoints/train_<jobid>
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
  `logs/checkpoints/` (ignored by git, in your project quota). Load it like
  a model of the Hub, by its path:

    ```bash
    srun python inference/generate_hf.py --model logs/checkpoints/train_<jobid>
    ```

    A base model trained on raw text continues the text in the style of
    the dataset: it does not follow instructions like an `-Instruct` model.

| Failure | Cause |
|---|---|
| `LocalEntryNotFoundError` | model not downloaded: `hf download <repo_id>` on a login node (see [Download a model](../data-models/models.md)) |
| `FileNotFoundError` on the dataset | dataset not downloaded, or wrong `--dataset` path (see [Get a dataset](../data-models/datasets.md)) |
| `[FAIL] dataset: no column 'text'` | your dataset names its text column differently: `--column <name>` |
| `out of memory` | lower `--batch-size` or `--seq-len`; on MI250X, a GCD has 64 GB |
| `device=cpu` and `[WARN] no GPU visible` | run with `srun` inside an allocation, or in a job |
| `sbatch: error: Problem with your account on project <project>_mi300` | `env.sh` not sourced in this shell, or `ACCOUNT` not set: see [Set up your environment](../getting-started/setup.md) |

## Reference result

| Partition | Load | Throughput | Peak memory | Validation loss | Elapsed |
|---|---|---|---|---|---|
| MI300A | 6.6 s | 36402 tokens/s | 32.8 GiB | 2.949 → 2.479 | 00:01:53 |
| MI250X | 4.5 s | 14253 tokens/s | 32.6 GiB | 2.948 → 2.479 | 00:02:55 |

uv environment (torch 2.14.0+rocm10.1.0), measured 2026-12-04. The training
loop itself took 47 s on MI300A and 116 s on MI250X (one GCD). Elapsed:
`sacct -X -j <jobid> -o Elapsed`.

Ref: [PyTorch, automatic mixed precision](https://pytorch.org/docs/stable/amp.html)