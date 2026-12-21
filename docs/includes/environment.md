On a login node, get the handbook files and create your copy of Adastra's
prebuilt AI environment (a few minutes). Once for all the pages of the
handbook:

```bash
cd $WORKDIR
git clone https://github.com/emile-salaun/cines.ai-handbook.git

mkdir -p $WORKDIR/envs
export AI_VENV_PATH=$WORKDIR/envs/venv-0.8.0-torch2.11.0-rocm7.2.0
module purge
module load develop
module load AI-develop
module load venv/0.8.0+torch2.11.0+rocm7.2.0
```

Then activate it, in every new shell:

```bash
source $WORKDIR/envs/venv-0.8.0-torch2.11.0-rocm7.2.0/bin/activate.poverlay
```