# Generate images with Diffusers

**Goal:** generate images from text prompts with Diffusers on one GPU, and
measure the time per image.

**Before you start:** a login shell in the repository, after `source env.sh`
(see [Set up your environment](../getting-started/setup.md)); Diffusers
installed (see the [Requirements](index.md#requirements) of this chapter);
the model downloaded once on a login node, about 34 GB in `$HF_HOME`
(see [Download a model](../data-models/models.md)):

```bash
hf download black-forest-labs/FLUX.1-schnell \
    --exclude "flux1-schnell.safetensors" --exclude "ae.safetensors"
```

The two excluded files hold the same model in another format (24 GB) that
Diffusers does not use. If the download stops, run the same command again:
it resumes.

A diffusion model starts from random noise and removes it step by step,
guided by the prompt. FLUX.1-schnell (12B parameters, Apache 2.0 license) is
trained to do it in 4 steps. In bf16 it needs about 34 GB: it fits one
MI300A and one MI250X GCD.

## Command

`inference/generate_diffusers.sh` is built from the [template](../getting-started/templates.md)
`slurm/single_gpu.sh`. It runs `inference/generate_diffusers.py`: 8 images
of 1024×1024 pixels, 4 steps each, one at a time, after one untimed image.

=== "MI300A"

    ```bash
    sbatch inference/generate_diffusers.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 inference/generate_diffusers.sh
    ```

Another model or other settings, in an [interactive session](../getting-started/interactive.md):

```bash
srun python inference/generate_diffusers.py \
    --model <repo_id> --steps <n> --guidance-scale <g>
```

Take `--steps` and `--guidance-scale` from the model card. Each image `i`
uses the seed `--seed + i`: the same command gives the same images.
Outputs are named after the job: in the same interactive session, a second
run overwrites the first one; give it another `--output-dir`.

## What to look at

```text
model=black-forest-labs/FLUX.1-schnell images=8 batch_size=1 steps=4 guidance_scale=0.0 size=1024x1024 device=cuda
load: <t> s
generation: 8 images, <t> s
throughput: <t> s/image, <n> images/s
memory: <n> GiB peak
images: logs/generations/generate_diffusers_<jobid>/
```

- Messages `Could not reach the Hub … offline mode is enabled`, then `Will
  try to load from local cache`, are normal: Diffusers tries the Hub first.
- `throughput`: time per image, model loading and the first image excluded.
- `memory`: peak GPU memory. On MI250X, a GCD has 64 GB.
- `images`: `000.png`, `001.png`, … and `prompts.jsonl` (image, prompt,
  seed). To look at them, copy them to your computer, as in
  [Get a dataset](../data-models/datasets.md) in the other direction.

| Failure | Cause |
|---|---|
| `No module named 'diffusers'` | Diffusers not installed: see the [Requirements](index.md#requirements) of this chapter |
| `Cannot initialize model with low cpu memory usage because accelerate was not found` | slower loading: install Accelerate too (uv environment: `uv sync --locked --group inference`, which has both) |
| `LocalEntryNotFoundError`, or an error about missing files in offline mode | model not downloaded: the `hf download` command above, on a login node |
| `out of memory` | image size or `--batch-size` too large for the GPU: lower them |
| noisy or blurry images | `--steps` or `--guidance-scale` do not suit the model: take them from its model card |
| `device=cpu` and `[WARN] no GPU visible` | run with `srun` inside an allocation, or in a job |
| `sbatch: error: Problem with your account on project <project>_mi300` | `env.sh` not sourced in this shell, or `ACCOUNT` not set: see [Set up your environment](../getting-started/setup.md) |

## Reference result

| Partition | Load | Time per image | Peak memory | Status |
|---|---|---|---|---|
| MI300A | — | 1.56 s | 33.9 GiB | measured 2026-12-04 |
| MI250X | — | 4.19 s | 34.8 GiB | measured 2026-12-04 |

uv environment. Load to be measured again with Accelerate installed.

Ref: [Diffusers, text-to-image](https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation),
[FLUX.1-schnell model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell).