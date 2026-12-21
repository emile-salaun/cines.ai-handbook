# Generate images with Diffusers

**Goal:** generate images from text prompts with Diffusers on one GPU, and
measure the time per image.

A diffusion model starts from random noise and removes it step by step,
guided by the prompt. FLUX.1-schnell (12B parameters, Apache 2.0 license) is
trained to do it in 4 steps. In bf16 it needs about 34 GB: it fits one
MI300A and one MI250X GCD.

The example is two files, in `inference/`. They need nothing else from the
handbook: copy them into your own project and adapt them.

??? example "`generate_diffusers.sh`: the job script"

    ```bash
    --8<-- "inference/generate_diffusers.sh"
    ```

??? example "`generate_diffusers.py`: the Python script"

    ```python
    --8<-- "inference/generate_diffusers.py"
    ```

## Setup

### Files and Python environment

--8<-- "docs/includes/environment.md"

### Packages

Diffusers and Accelerate are not in the prebuilt environment: install them
once into your copy of it, on a login node, after the activation above:

```bash
python -m pip install "diffusers>=0.42.1" accelerate
```

Diffusers 0.42.1 fixes a security issue in `from_pretrained`.

### Model

Compute nodes have no internet access: download the model first, on a login
node (about 34 GB).

```bash
export HF_HOME=$WORKDIR/hf      # (1)!
hf download black-forest-labs/FLUX.1-schnell \
    --exclude "flux1-schnell.safetensors" --exclude "ae.safetensors"
```

1. Where Hugging Face stores the models; the default is in `$HOME`, which is
   too small. The job script uses the same directory: if you change it,
   `export` it in the shell where you run `sbatch` too.

The two excluded files hold the same model in another format (24 GB) that
Diffusers does not use. If the download stops, run the same command again:
it resumes.

### Slurm project

In `generate_diffusers.sh`, replace `<project>` with your project
(`myproject -l` lists them).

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
    sbatch generate_diffusers.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 generate_diffusers.sh
    ```

By default: 8 images of 1024×1024 pixels, 4 steps each, one at a time,
after one untimed image. Options after the script name go to
`generate_diffusers.py`:

```bash
sbatch generate_diffusers.sh --model <repo_id> --steps <n> --guidance-scale <g>
```

Take `--steps` and `--guidance-scale` from the model card. Each image `i`
uses the seed `--seed + i`: the same command gives the same images.

## What to look at

In `generate_diffusers_<jobid>.out`, next to the scripts:

```text
model=black-forest-labs/FLUX.1-schnell images=8 batch_size=1 steps=4 guidance_scale=0.0 size=1024x1024 device=cuda
load: <t> s
generation: 8 images, <t> s
throughput: <t> s/image, <n> images/s
memory: <n> GiB peak
images: generate_diffusers_<jobid>/
```

- Messages `Could not reach the Hub … offline mode is enabled`, then `Will
  try to load from local cache`, are normal: Diffusers tries the Hub first.
- `throughput`: time per image, model loading and the first image excluded.
- `memory`: peak GPU memory. On MI250X, a GCD has 64 GB.
- `images`: `000.png`, `001.png`, … and `prompts.jsonl` (image, prompt,
  seed), next to the scripts. To look at them, copy them to your computer,
  as in [Get a dataset](../data-models/datasets.md) in the other direction.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `<project>` not replaced: see [Slurm project](#slurm-project) |
| `activate.poverlay: No such file or directory` | environment not created, or in another directory: see [Files and Python environment](#files-and-python-environment) |
| `can't open file '…/generate_diffusers.py'` | job submitted from another directory: submit it from the directory of the two files |
| `No module named 'diffusers'` | Diffusers not installed: see [Packages](#packages) |
| `Cannot initialize model with low cpu memory usage because accelerate was not found` | Accelerate not installed: see [Packages](#packages) |
| `LocalEntryNotFoundError`, or an error about missing files in offline mode | model not downloaded: the `hf download` command above, on a login node |
| `out of memory` | image size or `--batch-size` too large for the GPU: lower them |
| noisy or blurry images | `--steps` or `--guidance-scale` do not suit the model: take them from its model card |

## Reference result

| Partition | Load | Time per image | Peak memory | Status |
|---|---|---|---|---|
| MI300A | — | 1.56 s | 33.9 GiB | measured 2026-12-04 |
| MI250X | — | 4.19 s | 34.8 GiB | measured 2026-12-04 |

Prebuilt environment. Load to be measured again with Accelerate installed.

Ref: [Diffusers, text-to-image](https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation),
[FLUX.1-schnell model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell).
