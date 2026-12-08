"""inference/common.py - Prompts, answers file and vLLM parallel sizes shared by the
inference examples, so that their throughputs compare on the same prompts.

Usage (shell): python inference/common.py <model>   # prints "<tensor> <pipeline>"
"""

import os
import sys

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


def prompt_list(n):
    """n prompts, cycling through PROMPTS."""
    return [PROMPTS[i % len(PROMPTS)] for i in range(n)]


def output_path(output_dir, script):
    """<output dir>/<script>_<job id>.jsonl, named like the job log;
    default output dir: logs/generations/ in the repository."""
    if not output_dir:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(repo, "logs", "generations")
    job = os.environ.get("SLURM_JOB_ID", "local")
    return os.path.join(output_dir, f"{script}_{job}.jsonl")


def parallel_sizes(model, gpus_per_node, nnodes):
    """(tensor parallel, pipeline parallel) for vLLM: tensor parallel over all GPUs
    when the attention heads of the model allow it, else tensor parallel within
    each node and pipeline parallel across the nodes."""
    from transformers import AutoConfig  # here: vllm_client.py imports this file

    config = AutoConfig.from_pretrained(model).get_text_config()
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads

    def fits(tp):  # vLLM: heads split evenly; KV heads split or copied evenly
        return heads % tp == 0 and (kv_heads % tp == 0 if kv_heads >= tp else tp % kv_heads == 0)

    total = gpus_per_node * nnodes
    return (total, 1) if fits(total) else (gpus_per_node, nnodes)


if __name__ == "__main__":
    gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", "1"))
    nodes = int(os.environ.get("SLURM_NNODES", "1"))
    print(*parallel_sizes(sys.argv[1], gpus, nodes))