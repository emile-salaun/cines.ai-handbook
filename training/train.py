#!/usr/bin/env python3
"""Fine-tune a causal language model on one GPU: bf16 mixed precision, plain PyTorch loop.

Usage: sbatch training/train.sh, or in an allocation:
    srun python training/train.py [--model <repo_id or dir>] [--dataset <dir>]
        [--max-steps <n>] [--batch-size <n>] [--seq-len <n>] [--output-dir <dir>]
Same on MI300A and MI250X. Saves the final model (bf16) to <output dir>/train_<job id>/.
Ref: https://pytorch.org/docs/stable/amp.html
"""

import argparse
import math
import os
import sys
import time

import torch

# MI300A: slow bf16 GEMMs with hipBLASLt; TORCH_BLAS_PREFER_HIPBLASLT=0 is not enough.
torch.backends.cuda.preferred_blas_library("cublas")

import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

WARMUP_STEPS = 10      # learning rate warm-up
TIMING_SKIP = 5        # first steps (kernel selection) left out of the throughput
EVAL_BATCHES = 20      # validation batches, the same before and after training


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--model", default="Qwen/Qwen2.5-0.5B", help="Hugging Face id or local directory (%(default)s)")
    add("--dataset", help="local dataset directory (default: $WORKDIR/datasets/wikitext)")
    add("--config", help="dataset configuration (default: wikitext-2-raw-v1 for the default dataset)")
    add("--column", default="text", help="text column (%(default)s)")
    add("--max-steps", type=int, default=200, help="optimizer steps (%(default)s)")
    add("--batch-size", type=int, default=8, help="sequences per step (%(default)s)")
    add("--seq-len", type=int, default=1024, help="tokens per sequence (%(default)s)")
    add("--lr", type=float, default=2e-5, help="peak learning rate (%(default)s)")
    add("--log-every", type=int, default=20, help="steps between log lines (%(default)s)")
    add("--output-dir", help="checkpoint directory (default: logs/checkpoints)")
    return parser.parse_args()


def checkpoint_path(output_dir):
    """<output dir>/train_<job id>, named like the job log; default: logs/checkpoints/."""
    if not output_dir:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(repo, "logs", "checkpoints")
    return os.path.join(output_dir, f"train_{os.environ.get('SLURM_JOB_ID', 'local')}")


def load_blocks(path, config, split, column, tokenizer, seq_len):
    """Tokenize the non-empty rows of a split, join them as they are,
    cut the stream into blocks of seq_len tokens: tensor (blocks, seq_len)."""
    from datasets import disable_progress_bars, load_dataset

    disable_progress_bars()  # readable logs
    dataset = load_dataset(path, config, split=split)
    if column not in dataset.column_names:
        raise KeyError(f"no column '{column}' (columns: {', '.join(dataset.column_names)}): "
                       "give --column <name>")
    rows = [text for text in dataset[column] if text.strip()]
    # No end token between rows (as the Transformers run_clm example): wikitext
    # rows are lines of the same article; with an end token after each one,
    # the model learns to stop after a few words.
    stream = []
    for ids in tokenizer(rows)["input_ids"]:
        stream.extend(ids)
    n_blocks = len(stream) // seq_len
    return torch.tensor(stream[:n_blocks * seq_len]).view(n_blocks, seq_len)


def lr_factor(step, max_steps):
    """Linear warm-up, then cosine decay down to 10% of the peak learning rate."""
    warmup = min(WARMUP_STEPS, max_steps)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def evaluate(model, blocks, batch_size, device):
    """Mean loss on the first EVAL_BATCHES batches of the validation blocks."""
    model.eval()
    losses = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for i in range(0, min(len(blocks), EVAL_BATCHES * batch_size), batch_size):
            x = blocks[i:i + batch_size].to(device)
            losses.append(model(input_ids=x, labels=x).loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    dataset, config = args.dataset, args.config
    if dataset is None:  # handbook example dataset
        if not os.environ.get("WORKDIR"):
            print("[FAIL] WORKDIR is not set (not on Adastra?): give --dataset <dir>")
            return 1
        dataset = os.path.join(os.environ["WORKDIR"], "datasets", "wikitext")
        config = config or "wikitext-2-raw-v1"
    if not torch.cuda.is_available():
        print("[WARN] no GPU visible: running on CPU")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    transformers.utils.logging.disable_progress_bar()  # "Loading weights" bar
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Weights in fp32: the optimizer updates them in full precision; autocast
    # runs the matrix products in bf16. safetensors only: no pickle when loading.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, use_safetensors=True
    ).to(device)
    load_time = time.perf_counter() - start
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model={args.model} params={n_params:.0f}M steps={args.max_steps} "
          f"batch_size={args.batch_size} seq_len={args.seq_len} device={device}", flush=True)

    try:
        train = load_blocks(dataset, config, "train", args.column, tokenizer, args.seq_len)
        valid = load_blocks(dataset, config, "validation", args.column, tokenizer, args.seq_len)
    except KeyError as exc:
        print(f"[FAIL] dataset: {exc.args[0]}")
        return 1
    if len(train) < args.batch_size or len(valid) == 0:
        print(f"[FAIL] dataset too small: {len(train)} train, {len(valid)} validation blocks "
              f"of {args.seq_len} tokens: lower --seq-len or --batch-size")
        return 1
    print(f"data: {len(train)} train, {len(valid)} validation blocks of {args.seq_len} tokens")
    print(f"load: {load_time:.1f} s", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, args.max_steps)
    )
    loader = torch.utils.data.DataLoader(
        train, batch_size=args.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(0),
    )

    print(f"validation loss before: {evaluate(model, valid, args.batch_size, device):.3f}",
          flush=True)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    model.train()
    tokens_per_step = args.batch_size * args.seq_len
    step, timed_start = 0, None
    train_start = log_start = time.perf_counter()
    while step < args.max_steps:
        for x in loader:  # one pass over the data, repeated until max_steps
            x = x.to(device)
            # bf16 autocast: no GradScaler needed (bf16 has the exponent range of fp32).
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss  # labels shifted by the model
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == TIMING_SKIP:
                sync()
                timed_start = time.perf_counter()
            if step % args.log_every == 0 or step == args.max_steps:
                loss_value = loss.item()  # waits for the GPU
                now = time.perf_counter()
                steps_done = step % args.log_every or args.log_every
                print(f"step {step}/{args.max_steps} | loss {loss_value:.3f} | "
                      f"lr {scheduler.get_last_lr()[0]:.1e} | "
                      f"{steps_done * tokens_per_step / (now - log_start):.0f} tokens/s", flush=True)
                log_start = now
            if step == args.max_steps:
                break
    sync()
    end = time.perf_counter()

    print(f"validation loss after: {evaluate(model, valid, args.batch_size, device):.3f}")
    print(f"training: {step} steps, {step * tokens_per_step} tokens, {end - train_start:.1f} s")
    if timed_start is not None and step > TIMING_SKIP:
        timed_tokens = (step - TIMING_SKIP) * tokens_per_step
        print(f"throughput: {timed_tokens / (end - timed_start):.0f} tokens/s "
              f"(steps {TIMING_SKIP + 1}-{step})")
    if device == "cuda":
        print(f"memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak")

    path = checkpoint_path(args.output_dir)
    model.to(torch.bfloat16).save_pretrained(path)  # final model only, no optimizer state
    tokenizer.save_pretrained(path)
    print(f"checkpoint: {os.path.relpath(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())