#!/bin/bash
#SBATCH --job-name=0371_gm31
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --time=36:00:00
set -u
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp" APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p $HOME/polar_out $HOME/tmp
apptainer exec --nv --bind /data --env PHASE=${PHASE} --env NODE=${NODE:-0} --env GPW=${GPW:-2} --env DMAP=${DMAP:-balanced} \
  /data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif \
  bash $HOME/PoLar/scripts/mdx/gm31_pipeline.sh
