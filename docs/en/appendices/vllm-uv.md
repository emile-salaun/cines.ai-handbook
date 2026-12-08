# Build vLLM in a uv environment

**Goal:** vLLM in a uv environment with a recent PyTorch (ROCm 10.1), for
the [vLLM pages](../inference/vllm.md) of the handbook.

**Before you start:** `uv` installed and a login shell in the handbook
repository (see [Build your own environment](own-env.md#install-uv)).

!!! cines "For now"
    vLLM is not in the handbook's uv environment yet (`uv.lock`). Until it
    is, build it in an environment of your own, as below. The prebuilt
    environment already has vLLM: nothing to build there.

The vLLM wheels are built for their own PyTorch and ROCm versions. With
another PyTorch, here 2.14 for ROCm 10.1, vLLM is compiled from source
against the PyTorch of the environment.

| Package | Version | From |
|---|---|---|
| `torch`, `torchvision`, `torchaudio` | 2.14.0, 0.29.2, 2.11.0.3 (`+rocm10.1.0`) | AMD index |
| ROCm SDK (`rocm[libraries,devel]`) | 10.1.0 | AMD index |
| `vllm` | 0.29.0, compiled from source | GitHub tag `v0.29.0` |
| `runai-model-streamer` | 0.18.1 | PyPI |
| `amdsmi` | the module of the ROCm SDK | a `.pth` file |

Everything below runs on a login node, in one shell.

## PyTorch and the ROCm SDK

```bash
uv venv --python 3.12 $WORKDIR/vllm-env
source $WORKDIR/vllm-env/bin/activate
AMD=https://stable.repo.amd.com/rocm/whl-next/
uv pip install --extra-index-url "$AMD" \
    "torch[device-gfx942,device-gfx90a]==2.14.0+rocm10.1.0" \
    "torchvision[device-gfx942,device-gfx90a]==0.29.2+rocm10.1.0" \
    "torchaudio==2.11.0.3+rocm10.1.0" \
    "rocm[libraries,devel,device-gfx942,device-gfx90a]==10.1.0"   # (1)!
```

1. `device-*`: the GPU code of MI300A (`gfx942`) and MI250X (`gfx90a`).
   Without it in `torchvision`, its import starts the GPU runtime for
   nothing.

Then run the `rocm-sdk init` and `export` lines of
[Compile extensions](own-env.md#compile-extensions) (`ROCM_PATH`, `PATH`,
`LD_LIBRARY_PATH`, `PYTORCH_ROCM_ARCH`, `MAX_JOBS`, …) in the same shell.

## vLLM

```bash
uv pip install "cmake>=3.26.1,<4" ninja "packaging>=24.2" \
    "setuptools>=77.0.3,<81" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel jinja2
uv pip install --extra-index-url "$AMD" --no-build-isolation \
    "vllm @ git+https://github.com/vllm-project/vllm.git@v0.29.0"   # (1)!
uv pip install "runai-model-streamer==0.18.1"                     # (2)!
```

1. Compiles vLLM for the PyTorch of the environment: long, on the login
   node. `--no-build-isolation`: the build uses the PyTorch already
   installed, not the one vLLM asks for.
2. The weight loader of the handbook scripts (`load_format="runai_streamer"`).

vLLM finds the AMD GPUs with the `amdsmi` module, which the ROCm SDK ships
in a directory Python does not search. A `.pth` file adds it:

```bash
python - <<'EOF'
import pathlib, sysconfig, _rocm_sdk_core
amdsmi = pathlib.Path(_rocm_sdk_core.__file__).resolve().parent / "share" / "amd_smi"
pathlib.Path(sysconfig.get_path("purelib"), "rocm_amdsmi.pth").write_text(f"{amdsmi}\n")
EOF
```

## Use it with the handbook job scripts

In the handbook's `env.local.sh`:

```bash
AI_ENV=uv
AI_UV_VENV_PATH=$WORKDIR/vllm-env
```

Then `source env.sh`: the `[env] Python environment (uv)` line shows
`vllm-env`.

## Check

=== "MI300A"

    ```bash
    srun --constraint=MI300 --gpus-per-node=1 --time=00:05:00 python -c \
        "from vllm.platforms import current_platform as p; print(type(p).__name__)"
    ```

=== "MI250X"

    ```bash
    srun --constraint=MI250 --gpus-per-node=1 --cpus-per-task=8 --time=00:05:00 python -c \
        "from vllm.platforms import current_platform as p; print(type(p).__name__)"
    ```

```text
RocmPlatform
```

Then run [Batch generation with vLLM](../inference/vllm.md).

## Pitfalls

| Symptom | Cause, fix |
|---|---|
| `UnspecifiedPlatform`, or `RuntimeError: Device string must not be empty` in a job | `amdsmi` not importable: write the `.pth` file again, in this environment; or a CUDA build of vLLM (installed without `--no-build-isolation`): build it again. |
| `import vllm` fails with `undefined symbol` | vLLM compiled against another PyTorch: build it again after installing PyTorch. |
| Compilation fails, `hip` headers or `hipcc` not found | The SDK `export` lines were not run in this shell: run them, then the vLLM line again. |
| `No module named 'runai_model_streamer'` | `uv pip install "runai-model-streamer==0.18.1"`. |
| `NCCL error: unhandled cuda error` at start-up | vLLM forked its processes: the handbook `.sh` scripts set `VLLM_WORKER_MULTIPROC_METHOD=spawn`; set it in your own scripts. |
| `[env] Python environment (prebuilt)` instead of `(uv)` | `AI_ENV=uv` missing from `env.local.sh`, or `env.sh` not sourced again after the edit. |

Ref: [vLLM, Installation on ROCm (build from source)](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html),
[AMD, Install PyTorch for ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).