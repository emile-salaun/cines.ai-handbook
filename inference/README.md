# inference/

Scripts of chapter 3, *Inference*. Each script comes with its ready-to-run job (`.sh`).

| Script | What it does |
|---|---|
| `generate_hf.py`, `generate_hf.sh` | batch text generation with Transformers, one GPU |
| `vllm_batch.py`, `vllm_batch.sh` | batch text generation with vLLM, whole node (tensor parallel) |

vLLM serving and Diffusers: in progress.