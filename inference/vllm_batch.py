#!/usr/bin/env python3
"""Batch text generation with vLLM on all GPUs of one node (tensor parallel):
throughput and answers (JSON Lines).

Usage: sbatch inference/vllm_batch.sh, or in a whole-node allocation:
    srun python inference/vllm_batch.py --tensor-parallel-size <GPUs> [--model <repo_id>] [--prompts <n>]
One Python process: vLLM starts one worker per GPU itself (no torchrun).
Tensor parallel splits every layer across the GPUs: the number of attention heads of
the model must be divisible by --tensor-parallel-size (Qwen2.5-32B: 40, so 4 or 8).
Same prompts and output format as generate_hf.py, to compare the throughputs.
Ref: https://docs.vllm.ai/en/latest/serving/offline_inference.html
"""

import argparse
import json
import os
import sys
import time

import torch

# MI300A: slow bf16 GEMMs with hipBLASLt; TORCH_BLAS_PREFER_HIPBLASLT=0 is not enough.
# Top level on purpose: the vLLM workers re-import this file (spawn) and run it too.
torch.backends.cuda.preferred_blas_library("cublas")

from vllm import LLM, SamplingParams  # noqa: E402

from generate_hf import PROMPTS, output_path  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Hugging Face model id")
    add("--tensor-parallel-size", type=int,
        default=int(os.environ.get("SLURM_GPUS_ON_NODE", "1")),
        help="GPUs the model is split across (default: GPUs of the job, $SLURM_GPUS_ON_NODE)")
    add("--prompts", type=int, default=512, help="number of prompts (%(default)s)")
    add("--max-new-tokens", type=int, default=128, help="(%(default)s)")
    add("--max-model-len", type=int, default=4096,
        help="longest prompt + answer, in tokens (%(default)s)")
    # MI300A: CPU and GPU share the APU memory; leave room for the CPU side.
    add("--gpu-memory-utilization", type=float, default=0.8,
        help="share of each GPU's memory vLLM may use: weights + KV cache (%(default)s)")
    add("--enforce-eager", action="store_true",
        help="no compilation and no graph capture: faster start, slower generation")
    add("--output-dir", help="answers directory (default: $SCRATCHDIR/handbook/vllm_batch)")
    return parser.parse_args()


def main():
    args = parse_args()
    path = output_path(args.output_dir, "vllm_batch")
    if path is None:
        print("[FAIL] SCRATCHDIR is not set (not on Adastra?): give --output-dir <dir>")
        return 1
    print(f"model={args.model} tensor_parallel_size={args.tensor_parallel_size} "
          f"prompts={args.prompts} max_new_tokens={args.max_new_tokens}", flush=True)

    # Weights, then compilation and graph capture (cached in VLLM_CACHE_ROOT).
    start = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        load_format="safetensors",  # no pickle (arbitrary code) when loading weights
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        seed=0,
    )
    print(f"load: {time.perf_counter() - start:.1f} s", flush=True)

    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.prompts)]
    # llm.chat applies the chat template of the model.
    conversations = [[{"role": "user", "content": p}] for p in prompts]
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)  # greedy

    llm.chat(conversations[:1], params, use_tqdm=False)  # warm-up: not timed

    # All prompts at once: vLLM schedules them itself (continuous batching).
    start = time.perf_counter()
    outputs = llm.chat(conversations, params, use_tqdm=False)
    elapsed = time.perf_counter() - start

    answers = [out.outputs[0].text for out in outputs]
    n_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for prompt, answer in zip(prompts, answers):
            f.write(json.dumps({"prompt": prompt, "answer": answer}) + "\n")

    # flush: before the shutdown messages of the vLLM workers.
    print(f"example: {prompts[0]!r} -> {answers[0][:200]!r}")
    print(f"generation: {len(prompts)} prompts, {n_tokens} tokens, {elapsed:.1f} s")
    print(f"throughput: {n_tokens / elapsed:.0f} tokens/s, {len(prompts) / elapsed:.2f} prompts/s")
    print(f"answers: {path}", flush=True)
    return 0


if __name__ == "__main__":  # required: the vLLM workers re-import this file
    sys.exit(main())