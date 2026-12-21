# Data & models

Compute nodes have no internet access. Models and datasets are downloaded on a
login node, then read offline by the jobs.

## Requirements

Both environments already have the packages of this chapter: the prebuilt
environment, and the base of the uv environment (no group).

| Package | Used for |
|---|---|
| [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub) | `hf` command: download, cache, login |
| [`transformers`](https://huggingface.co/docs/transformers) | load a model and its tokenizer (`from_pretrained`) |
| [`datasets`](https://huggingface.co/docs/datasets) | load a dataset by path (`load_dataset`), Arrow cache |
| [`safetensors`](https://huggingface.co/docs/safetensors) | weight format read with `use_safetensors=True` (installed with Transformers) |

## Where data lives

| What | Where | Purge |
|---|---|---|
| Hugging Face models | `$HF_HOME` (`$WORKDIR/hf`) | never |
| Your own models (checkpoints from elsewhere) | `$WORKDIR/models/<name>` | never |
| Your datasets | `$WORKDIR/datasets/<name>` | never |
| Public datasets provided by CINES (read-only) | `$DSDIR` | — |
| Dataset cache (Arrow files, rebuilt when missing) | `$HF_DATASETS_CACHE` (`$SCRATCHDIR/hf/datasets`) | 30 days unused |
| Job outputs, checkpoints | `$SCRATCHDIR/…` | 30 days unused |
| Outputs of the handbook examples | next to the scripts, in the directory you submit from | never |
| Your Hugging Face token | `$HF_TOKEN_PATH` (`~/.cache/huggingface/token`) | never |

`$SCRATCHDIR` is purged: copy the outputs and checkpoints you keep to
`$WORKDIR`.

Adastra sets `$WORKDIR`, `$SCRATCHDIR` and `$DSDIR`. The Hugging Face
variables are set by the job scripts (see
[What the job scripts set](../getting-started/setup.md#what-the-job-scripts-set)),
with the plain `export` lines to use in your own scripts.

On compute nodes (in a job, or a command started with `srun`), the job
scripts set `HF_HUB_OFFLINE=1`: `hf`, Transformers and Datasets read only
local files. Download on a login node; the shell of an
[interactive session](../getting-started/interactive.md) works too.

## Steps

<div class="cines-steps" markdown>

1. [Download a model](models.md): from the Hugging Face Hub into `$HF_HOME`,
   gated models included.
2. [Get a dataset](datasets.md): from `$DSDIR`, from the Hub, or from your
   own computer.
3. [Load a model and a dataset in a job](offline.md): offline load, and the
   lines to put in your own job.

</div>