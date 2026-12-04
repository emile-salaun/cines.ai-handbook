"""inference/common.py - Prompts and answers file shared by the inference examples,
so that their throughputs compare on the same prompts."""

import os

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
    """<output dir>/<job id>.jsonl; default $SCRATCHDIR/handbook/<script>.
    None without --output-dir and SCRATCHDIR."""
    if not output_dir:
        scratch = os.environ.get("SCRATCHDIR")
        if not scratch:
            return None
        output_dir = os.path.join(scratch, "handbook", script)
    return os.path.join(output_dir, f"{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl")