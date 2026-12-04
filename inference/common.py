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
    """<output dir>/<script>_<job id>.jsonl, named like the job log;
    default output dir: logs/generations/ in the repository."""
    if not output_dir:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(repo, "logs", "generations")
    job = os.environ.get("SLURM_JOB_ID", "local")
    return os.path.join(output_dir, f"{script}_{job}.jsonl")