#!/usr/bin/env python3
"""Batch text generation with vLLM on all GPUs of the job (tensor parallel):
throughput and answers (JSON Lines).

Usage: sbatch vllm_batch.sh [--model <repo_id>] [--prompts <n>]
One Python process per job: vLLM starts one worker per GPU itself (no torchrun).
On several nodes, the other nodes run `vllm_batch.py --headless`: vLLM workers only.
Tensor parallel splits every layer across the GPUs: the number of attention heads of
the model must be divisible by --tensor-parallel-size (Qwen2.5-32B: 40).
By default, tensor parallel over the GPUs of one node and pipeline parallel
over the nodes. Same prompts and output format as generate_hf.py, to compare
the throughputs.
Ref: https://docs.vllm.ai/en/latest/serving/offline_inference.html
"""

import argparse
import json
import os
import shlex
import sys
import time

import torch

# MI300A: slow bf16 GEMMs with hipBLASLt; TORCH_BLAS_PREFER_HIPBLASLT=0 is not enough.
# Top level on purpose: the vLLM workers re-import this file (spawn) and run it too.
torch.backends.cuda.preferred_blas_library("cublas")

from vllm import LLM, SamplingParams  # noqa: E402

# The same prompts as generate_hf.py and vllm_client.py, to compare the throughputs.
PROMPTS = (
    "Explain what a GPU is in two sentences.",
    "Write a haiku about supercomputers.",
    "Give three tips to write clean Python code.",
    "What is the difference between a process and a thread?",
    "Summarize the water cycle for a ten-year-old.",
    "Translate 'The job finished successfully' into French.",
    "List four uses of large language models in science.",
    "Why does training a neural network need a lot of memory?",
)


def env_int(name, default):
    return int(os.environ.get(name, default))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Hugging Face model id")
    add("--tensor-parallel-size", type=int, default=env_int("SLURM_GPUS_ON_NODE", 1),
        help="GPUs every layer is split across (default: $SLURM_GPUS_ON_NODE)")
    add("--pipeline-parallel-size", type=int, default=env_int("SLURM_NNODES", 1),
        help="groups of layers, one per node (default: $SLURM_NNODES)")
    add("--nnodes", type=int, default=env_int("SLURM_NNODES", 1),
        help="nodes of the job (default: $SLURM_NNODES)")
    add("--master-addr", default="127.0.0.1",
        help="first node of the job, where this script runs without --headless")
    add("--headless", action="store_true",
        help="other nodes: start the vLLM workers of this node only (node rank: $SLURM_PROCID + 1)")
    add("--prompts", type=int, default=512, help="number of prompts (%(default)s)")
    add("--max-new-tokens", type=int, default=128, help="(%(default)s)")
    add("--max-model-len", type=int, default=4096,
        help="longest prompt + answer, in tokens (%(default)s)")
    # MI300A: CPU and GPU share the APU memory; leave room for the CPU side.
    add("--gpu-memory-utilization", type=float, default=0.8,
        help="share of each GPU's memory vLLM may use: weights + KV cache (%(default)s)")
    add("--enforce-eager", action="store_true",
        help="no compilation either: faster start, slower generation")
    add("--output-dir", default=".", help="answers directory (default: current directory)")
    return parser.parse_args()


def engine_settings(args):
    """vLLM settings, the same on every node."""
    return dict(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        dtype="bfloat16",
        # Run:ai Model Streamer: reads the safetensors files with several threads
        # (Lustre); safetensors only, no pickle (arbitrary code) when loading weights.
        load_format="runai_streamer",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        compilation_config={"cudagraph_mode": "NONE"},  # no CUDA graph capture
        seed=0,
        nnodes=args.nnodes,
        master_addr=args.master_addr,
    )


def headless_command(settings, node_rank):
    """`vllm serve --headless` with the same settings: the workers of one node."""
    cmd = ["vllm", "serve", settings["model"]]
    for key, value in settings.items():
        if key == "model" or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            cmd.append(flag)
        else:
            cmd += [flag, json.dumps(value) if isinstance(value, dict) else str(value)]
    return cmd + ["--node-rank", str(node_rank), "--headless"]


def main():
    args = parse_args()
    settings = engine_settings(args)
    if args.headless:
        cmd = headless_command(settings, env_int("SLURM_PROCID", 0) + 1)
        print(shlex.join(cmd), flush=True)
        os.execvp(cmd[0], cmd)  # replaces this process; ends with the job

    job = os.environ.get("SLURM_JOB_ID", "local")  # answers named like the job log
    path = os.path.join(args.output_dir, f"vllm_batch_{job}.jsonl")
    print(f"model={args.model} tensor_parallel_size={args.tensor_parallel_size} "
          f"pipeline_parallel_size={args.pipeline_parallel_size} "
          f"nnodes={args.nnodes} prompts={args.prompts} "
          f"max_new_tokens={args.max_new_tokens}", flush=True)

    # Weights, then compilation (cached in VLLM_CACHE_ROOT).
    start = time.perf_counter()
    llm = LLM(**settings, node_rank=0)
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

    os.makedirs(args.output_dir, exist_ok=True)
    with open(path, "w") as f:
        for prompt, answer in zip(prompts, answers):
            f.write(json.dumps({"prompt": prompt, "answer": answer}) + "\n")

    # flush: before the shutdown messages of the vLLM workers.
    print(f"example: {prompts[0]!r} -> {answers[0][:200]!r}")
    print(f"generation: {len(prompts)} prompts, {n_tokens} tokens, {elapsed:.1f} s")
    print(f"throughput: {n_tokens / elapsed:.0f} tokens/s, {len(prompts) / elapsed:.2f} prompts/s")
    print(f"answers: {os.path.normpath(path)}", flush=True)
    return 0


if __name__ == "__main__":  # required: the vLLM workers re-import this file
    sys.exit(main())