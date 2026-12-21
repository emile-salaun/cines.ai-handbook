# inference/

Scripts of chapter 3, *Inference*. Each script comes with its ready-to-run job (`.sh`).

| Script | What it does |
|---|---|
| `generate_hf.py`, `generate_hf.sh` | batch text generation with Transformers, one GPU; standalone: `cd inference`, then `sbatch generate_hf.sh` |
| `vllm_batch.py`, `vllm_batch.sh` | batch text generation with vLLM, one or more whole nodes (tensor parallel) |
| `vllm_serve.sh`, `vllm_client.py` | vLLM server (OpenAI API), one or more whole nodes, and its client in the same job |
| `generate_diffusers.py`, `generate_diffusers.sh` | image generation with Diffusers (FLUX.1-schnell), one GPU |
| `common.py` | prompts, answers file and vLLM parallel sizes shared by the vLLM and Diffusers examples |