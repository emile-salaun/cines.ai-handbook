#!/usr/bin/env python3
"""Client of a vLLM server (OpenAI API): one request alone (latency), then many requests
at once (throughput, latency under load); answers in JSON Lines.

Usage: run by vllm_serve.sh, or on the node of the server:
    python vllm_client.py [--base-url http://127.0.0.1:8000/v1] [--concurrency <n>]
Uses only the openai package (installed with vLLM): no GPU, no model files.
Ref: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time

from openai import APIConnectionError, AsyncOpenAI

# The same prompts as generate_hf.py and vllm_batch.py, to compare the throughputs.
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--base-url", default="http://127.0.0.1:8000/v1", help="server address (%(default)s)")
    add("--model", help="model name (default: the first one the server lists)")
    add("--prompts", type=int, default=512, help="number of requests (%(default)s)")
    add("--concurrency", type=int, default=64,
        help="requests in flight at the same time, like users (%(default)s)")
    add("--max-new-tokens", type=int, default=128, help="(%(default)s)")
    add("--output-dir", default=".", help="answers directory (default: current directory)")
    return parser.parse_args()


async def ask(client, model, prompt, max_tokens):
    """One chat request: (answer, generated tokens, seconds)."""
    start = time.perf_counter()
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,  # greedy (same answers as vllm_batch.py with --generation-config vllm)
    )
    return (response.choices[0].message.content, response.usage.completion_tokens,
            time.perf_counter() - start)


async def run(args, path):
    # The server has no API key by default; the client needs a value anyway.
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    try:
        model = args.model or (await client.models.list()).data[0].id
    except APIConnectionError:
        print(f"[FAIL] no server at {args.base_url}: is it running, on this node?")
        return 1
    print(f"model={model} base_url={args.base_url} prompts={args.prompts} "
          f"concurrency={args.concurrency} max_new_tokens={args.max_new_tokens}", flush=True)

    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.prompts)]
    await ask(client, model, prompts[0], args.max_new_tokens)  # warm-up: not timed
    answer, n, seconds = await ask(client, model, prompts[0], args.max_new_tokens)
    print(f"single request: {seconds:.2f} s, {n} tokens")
    print(f"example: {prompts[0]!r} -> {answer[:200]!r}", flush=True)

    # Many users at once: at most --concurrency requests in flight.
    limit = asyncio.Semaphore(args.concurrency)

    async def limited(prompt):
        async with limit:
            return await ask(client, model, prompt, args.max_new_tokens)

    start = time.perf_counter()
    results = await asyncio.gather(*(limited(p) for p in prompts))
    elapsed = time.perf_counter() - start
    await client.close()

    n_tokens = sum(n for _, n, _ in results)
    latencies = sorted(s for _, _, s in results)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(path, "w") as f:
        for prompt, (answer, _, _) in zip(prompts, results):
            f.write(json.dumps({"prompt": prompt, "answer": answer}) + "\n")

    print(f"load test: {len(prompts)} requests, {n_tokens} tokens, {elapsed:.1f} s")
    print(f"throughput: {n_tokens / elapsed:.0f} tokens/s, {len(prompts) / elapsed:.2f} requests/s")
    print(f"latency per request: median {statistics.median(latencies):.2f} s, "
          f"90th percentile {latencies[int(0.9 * (len(latencies) - 1))]:.2f} s")
    print(f"answers: {os.path.normpath(path)}", flush=True)
    return 0


def main():
    args = parse_args()
    job = os.environ.get("SLURM_JOB_ID", "local")  # answers named like the job log
    path = os.path.join(args.output_dir, f"vllm_serve_{job}.jsonl")
    return asyncio.run(run(args, path))


if __name__ == "__main__":
    sys.exit(main())