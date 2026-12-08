# Training & fine-tuning

Train and fine-tune on 1 GPU and 1 node: DDP, LoRA/PEFT, FSDP, DeepSpeed, Accelerate, bf16 mixed precision.

## Requirements

=== "Prebuilt"

    Step 1 needs only PyTorch, Transformers and Datasets: they are included.

    To be documented: PEFT, Accelerate and DeepSpeed for the later steps.

=== "uv"

    On a login node, from the repository root:

    ```bash
    module load python
    uv sync --locked --group training
    ```

## Steps

<div class="cines-steps" markdown>

1. [Fine-tune on one GPU](single-gpu.md): a plain PyTorch loop in bf16 mixed
   precision, validation loss, saved model.

</div>

!!! cines "In progress"
    Next steps: DDP on one node, LoRA with PEFT, FSDP, Accelerate and
    DeepSpeed.