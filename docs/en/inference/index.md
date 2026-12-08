# Inference

Batch generation with Transformers, LLM batch inference and serving with vLLM
on a whole node, and image generation with Diffusers.

## Requirements

=== "Prebuilt"

    Transformers and vLLM (with the `openai` client) are included.
    Diffusers is not: install it once into your copy of the prebuilt
    environment, on a login node, from the repository root:

    ```bash
    source env.sh
    python -m pip install "diffusers>=0.42.1"
    ```

    Diffusers 0.42.1 fixes a security issue in `from_pretrained`.

    The vLLM steps read the weights with the Run:ai Model Streamer. If
    `python -c "import runai_model_streamer"` fails, install it the same way:
    `python -m pip install runai-model-streamer`.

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
3. [Serve a model with vLLM](serve.md): the same model behind an OpenAI API
   server, latency and throughput.
4. [Generate images with Diffusers](diffusers.md): FLUX.1-schnell on one GPU,
   time per image.

</div>