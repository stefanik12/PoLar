#!/bin/bash
#SBATCH --job-name=0371_conf_layers
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1:30:00
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"; export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HOME}/polar_out/logs"
apptainer exec --nv --bind /data \
  --env HF_HOME="${HF_CACHE_DIR}" --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  --env PYTHONPATH="${PROJECT_DIR}" --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
  --pwd "${PROJECT_DIR}" "${SIF}" \
  /bin/bash -c "source ${VENV_DIR}/bin/activate && python extract_confidence_layers.py --out ${HOME}/polar_out/conf_layers.json"
