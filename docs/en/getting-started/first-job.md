# First job

**Goal:** run a Python script on one GPU and check the environment.

**Before you start:** a login shell in the repository, with your project set
(see [Set up your environment](setup.md)), and the handbook example assets
downloaded.

`diagnostics/check_env.sh` is a ready-to-run batch script, built from the
[template](templates.md) `slurm/single_gpu.sh`. Open it: every line is
explained in the template.

## Command

Submit from the `diagnostics/` directory:

```bash
cd $WORKDIR/cines.ai-handbook/diagnostics
```

=== "MI300A"

    ```bash
    sbatch check_env.sh
    ```

=== "MI250X"

    ```bash
    sbatch --constraint=MI250 --cpus-per-task=8 check_env.sh
    ```

Follow the job with `squeue --me`, then read the log:

```bash
cat check_env_<jobid>.out
```

## What to look at

The log is `check_env_<jobid>.out`, next to the script in `diagnostics/`.
It starts with the output of `check_env.py`:

- One `[OK]` line per check, and `All checks passed.` at the end.
- `GPU 0 matmul`: the architecture is `gfx942` on MI300A, `gfx90a` on MI250X.
- `offline load of Qwen/Qwen2.5-0.5B`: the model is read from your cache,
  without internet.
- `[WARN] aws-ofi-rccl plugin not found`: no effect on one node; it only
  matters for jobs on several nodes.

Once the job has ended, Slurm gives its state, exit code and run time:

```bash
sacct -X -j <jobid> -o JobID,JobName,State,ExitCode,Elapsed
```

```text
JobID           JobName      State ExitCode    Elapsed
------------ ---------- ---------- -------- ----------
<jobid>       check_env  COMPLETED      0:0   <hh:mm:ss>
```

| Failure | Cause |
|---|---|
| `sbatch: error: Problem with your account on project <project>_mi300` | `--account` not set on the script and no `SBATCH_ACCOUNT` in `~/.bashrc`: see [Set up your environment](setup.md) |
| `offline load` fails | model not downloaded: `bash setup/download_assets.sh` on a login node |
| `can't open file '…/check_env.py'` | submitted outside `diagnostics/`: submit from that directory |
| `State` is `FAILED`, `ExitCode` is not `0:0` | read the `[FAIL]` lines and the error at the end of the log |
| `State` is `TIMEOUT` | the job reached its `--time`: give a longer one on the `sbatch` command line |

## Reference result

The `Elapsed` value of `sacct`.

| Partition | Elapsed | Status |
|---|---|---|
| MI300A | 00:00:50 | measured 2026-11-13 |
| MI250X | 00:00:54 | measured 2026-11-13 |