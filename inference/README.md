# inference/

Scripts of chapter 3, *Inference*. Each script comes with its ready-to-run job (`.sh`).

| Script | What it does |
|---|---|
| `generate_hf.py`, `generate_hf.sh` | batch text generation with Transformers, one GPU; standalone: `cd inference`, then `sbatch generate_hf.sh` |
| `vllm_batch.py`, `vllm_batch.sh` | batch text generation with vLLM, one or more whole nodes (tensor parallel within a node, pipeline parallel across nodes); standalone: `cd inference`, then `sbatch vllm_batch.sh` |
| `vllm_serve.sh`, `vllm_client.py` | vLLM server (OpenAI API), one or more whole nodes, and its client in the same job; standalone: `cd inference`, then `sbatch vllm_serve.sh` |
| `generate_diffusers.py`, `generate_diffusers.sh` | image generation with Diffusers (FLUX.1-schnell), one GPU |
