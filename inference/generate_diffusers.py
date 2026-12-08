#!/usr/bin/env python3
"""Image generation with Diffusers on one GPU: time per image, peak memory, PNG files.

Usage: sbatch inference/generate_diffusers.sh, or in an allocation:
    srun python inference/generate_diffusers.py [--model <repo_id>] [--steps <n>] [--guidance-scale <g>]
Default: FLUX.1-schnell, 4 steps, no guidance, 1024x1024; about 34 GB in bf16, so it fits
one MI300A and one MI250X GCD (64 GB). For another model, take --steps and
--guidance-scale from its model card.
Ref: https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation
"""

import argparse
import json
import os
import sys
import time

import torch

# MI300A: slow bf16 GEMMs with hipBLASLt; TORCH_BLAS_PREFER_HIPBLASLT=0 is not enough.
torch.backends.cuda.preferred_blas_library("cublas")

import diffusers  # noqa: E402
import transformers  # noqa: E402
from diffusers import DiffusionPipeline  # noqa: E402

from common import output_path  # noqa: E402

PROMPTS = (
    "A lighthouse on a rocky coast at sunset, oil painting",
    "A red fox in a snowy forest, photograph",
    "A futuristic supercomputer room with green lights, digital art",
    "A bowl of ramen on a wooden table, studio photo",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--model", default="black-forest-labs/FLUX.1-schnell", help="Hugging Face model id")
    add("--images", type=int, default=8, help="number of images (%(default)s)")
    add("--batch-size", type=int, default=1, help="images per call (%(default)s)")
    add("--steps", type=int, default=4, help="denoising steps per image (%(default)s)")
    add("--guidance-scale", type=float, default=0.0,
        help="how closely to follow the prompt; 0 for FLUX.1-schnell (%(default)s)")
    add("--height", type=int, default=1024, help="(%(default)s)")
    add("--width", type=int, default=1024, help="(%(default)s)")
    add("--seed", type=int, default=0, help="image i uses seed + i: same images at every run")
    add("--output-dir", help="images directory (default: logs/generations)")
    return parser.parse_args()


def main():
    args = parse_args()
    path = output_path(args.output_dir, "generate_diffusers")
    out_dir = os.path.splitext(path)[0]  # <output dir>/generate_diffusers_<job id>/
    if not torch.cuda.is_available():
        print("[WARN] no GPU visible: running on CPU")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"model={args.model} images={args.images} batch_size={args.batch_size} "
          f"steps={args.steps} guidance_scale={args.guidance_scale} "
          f"size={args.width}x{args.height} device={device}", flush=True)

    diffusers.utils.logging.disable_progress_bar()
    transformers.utils.logging.disable_progress_bar()
    start = time.perf_counter()
    # safetensors only: no pickle (arbitrary code) when loading weights.
    pipe = DiffusionPipeline.from_pretrained(
        args.model, dtype=torch.bfloat16, use_safetensors=True  # dtype: diffusers >= 0.42
    ).to(device)
    pipe.set_progress_bar_config(disable=True)  # one bar per image otherwise
    print(f"load: {time.perf_counter() - start:.1f} s", flush=True)

    def generate(indices):
        prompts = [PROMPTS[i % len(PROMPTS)] for i in indices]
        generators = [torch.Generator(device).manual_seed(args.seed + i) for i in indices]
        with torch.inference_mode():
            return pipe(
                prompt=prompts,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                generator=generators,
            ).images

    generate([0])  # warm-up (GPU kernels, MIOpen search for the VAE): not timed
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    images = []
    start = time.perf_counter()
    for first in range(0, args.images, args.batch_size):
        images += generate(range(first, min(first + args.batch_size, args.images)))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "prompts.jsonl"), "w") as f:
        for i, image in enumerate(images):
            name = f"{i:03d}.png"
            image.save(os.path.join(out_dir, name))
            f.write(json.dumps({"image": name, "prompt": PROMPTS[i % len(PROMPTS)],
                                "seed": args.seed + i}) + "\n")

    print(f"generation: {len(images)} images, {elapsed:.1f} s")
    print(f"throughput: {elapsed / len(images):.2f} s/image, {len(images) / elapsed:.2f} images/s")
    if device == "cuda":
        print(f"memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak")
    print(f"images: {os.path.relpath(out_dir)}/", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())