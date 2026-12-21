# Set up your environment

**Goal:** a login shell where `sbatch` uses your project and Python is ready
for the handbook scripts. Done once; then one command per session.

## Once

On a login node:

```bash
cd $WORKDIR
git clone https://github.com/emile-salaun/cines.ai-handbook.git
cd cines.ai-handbook
```

The repository goes in `$WORKDIR`: not purged, and room for a Python
environment (`$HOMEDIR` is small).

### Slurm project

Set your project (`myproject -l` lists them) in one of two ways:

- Per script: edit the `#SBATCH --account=<project>` line, or pass
  `--account=<project>` on the `sbatch` / `salloc` command line.
- For every job: add it to `~/.bashrc`, so Slurm picks it up by default:

    ```bash
    echo 'export SBATCH_ACCOUNT=<project>' >> ~/.bashrc
    ```

Then open a new shell (or `source ~/.bashrc`).

### Python environment

=== "Prebuilt"

    Adastra's prebuilt AI environment, maintained by CINES. **Recommended.**

    --8<-- "docs/includes/environment.md"

    Ref: [CINES AI venv](https://dci.dci-gitlab.cines.fr/webextranet/software_stack/cines_software_stack/venv_ai.html#cines-ai-virtual-environments).

=== "uv"

    The handbook's environment, installed with [uv](https://docs.astral.sh/uv/)
    from `pyproject.toml` and `uv.lock`: the same versions for everyone,
    independent of the prebuilt environment. Install `uv` first, as in
    [Build your own environment](../appendix/own-env.md#install-uv).

    ```bash
    uv sync --locked
    source .venv/bin/activate
    ```

    `uv sync --locked` creates the environment in `.venv`, in the repository,
    with the exact versions of `uv.lock`: PyTorch for ROCm, Transformers,
    Hugging Face Hub. The first run downloads several GB.

    The base is enough for chapters 1 and 2. The other chapters need a
    dependency group, given in their *Requirements* block:

    ```bash
    uv sync --locked --group training
    ```

    Each `uv sync` installs the base and **only** the groups it names: groups
    of a previous run are removed. To keep several, name them all:
    `--group inference --group training`.

    Other versions or packages:
    [Build your own environment (uv)](../appendix/own-env.md).

    ??? note "Good to know"
        - **Compute nodes:** no internet. Run `uv sync` on a login node only.
        - **Modules:** system ROCm libraries and the `python` module's
          `PYTHONPATH` could shadow those of the environment. Load the modules
          you need after activating the environment, and `unset PYTHONPATH`
          if it is set.
        - **Disk space:** environment in the repository, in `$WORKDIR` (several
          GB); download cache in `$SCRATCHDIR/uv-cache`: free it with
          `uv cache clean`.

        Ref: [uv, Using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/).

Finally, download the models and the dataset of the handbook examples
(small models of about 1 GB each, listed in the script) into `$WORKDIR`:

```bash
bash setup/download_assets.sh
```

## Every session

```bash
cd $WORKDIR/cines.ai-handbook
```

Then activate your environment: `source $WORKDIR/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay`
(prebuilt) or `source .venv/bin/activate` (uv). Then `which python` points
into your environment.

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | no `--account` on the script or command line, and no `SBATCH_ACCOUNT` in `~/.bashrc` |
| `python: No such file or directory`, or `No module named 'torch'` | environment not activated in this shell |
| `Unable to find lockfile` | `uv sync --locked` run outside the repository root |

## What the job scripts set

Each job script is standalone: it activates the environment itself and sets
the offline and cache variables, instead of relying on your login shell.
In short, a script sets:

- `HF_HOME=$WORKDIR/hf` — model and hub cache.
- `HF_HUB_OFFLINE=1` — no internet on compute nodes.
- `HF_DATASETS_CACHE=$SCRATCHDIR/hf/datasets` — dataset cache (scripts that load a dataset).
- Other caches in `$SCRATCHDIR` (vLLM, Triton).
- A fresh MIOpen cache under `/tmp` for the job (`MIOPEN_USER_DB_PATH`,
  `MIOPEN_CUSTOM_CACHE_DIR`) — only in the scripts that use convolutions
  (`generate_diffusers.sh` and the `slurm/` templates).

To do the same by hand in a shell, export the same variables, for example:

```bash
export HF_HOME=$WORKDIR/hf
export HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=$SCRATCHDIR/hf/datasets
```
