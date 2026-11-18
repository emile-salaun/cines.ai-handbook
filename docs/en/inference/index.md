# Inference

Batch generation with Transformers, LLM batch inference and serving with vLLM
on a whole node, and image generation with Diffusers.

## Requirements

=== "Prebuilt"

    Transformers and vLLM are included: nothing to install.

=== "uv"

    On a login node, from the repository root:

    ```bash
    module load python
    uv sync --locked --group inference
    ```

    vLLM is not in the uv environment yet: use the prebuilt environment for
    the vLLM steps.

## Steps

<div class="cines-steps" markdown>

1. [Batch generation with Transformers](transformers.md): one GPU, any model
   of the Hub, throughput.
2. [Batch generation with vLLM](vllm.md): a 32B model split across all GPUs
   of a node, throughput.

</div>

!!! cines "In progress"
    vLLM serving and Diffusers are being written.