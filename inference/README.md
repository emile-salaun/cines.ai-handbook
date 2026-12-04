# inference/

Scripts of chapter 3, *Inference*. Each script comes with its ready-to-run job (`.sh`).

| Script | What it does |
|---|---|
| `generate_hf.py`, `generate_hf.sh` | batch text generation with Transformers, one GPU |
| `vllm_batch.py`, `vllm_batch.sh` | batch text generation with vLLM, whole node (tensor parallel) |
| `vllm_serve.sh`, `vllm_client.py` | vLLM server (OpenAI API), whole node, and its client in the same job |
| `generate_diffusers.py`, `generate_diffusers.sh` | image generation with Diffusers (FLUX.1-schnell), one GPU |
| `common.py` | prompts and answers file shared by the examples |