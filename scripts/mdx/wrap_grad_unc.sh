#!/bin/bash
#SBATCH --job-name=0371_grad_unc
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"; VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"; SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
B="${HOME}/polar_out/mcts_gsm8k_train_direct/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
B2="${HOME}/polar_out/mcts_gsm8k_direct/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
B3="${HOME}/polar_out/mcts_gsm8k_deep/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"; export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HOME}/polar_out/logs"
apptainer exec --nv --bind /data \
  --env HF_HOME="${HF_CACHE_DIR}" --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  --env PYTHONPATH="${PROJECT_DIR}" --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
  --pwd "${PROJECT_DIR}" "${SIF}" \
  /bin/bash -c "source ${VENV_DIR}/bin/activate && python extract_grad_uncertainty.py \
     --supervisions ${B} ${B2} ${B3} --out ${HOME}/polar_out/grad_uncertainty${TAG:-}.json \
     --per_dir ${PER_DIR:-500} --limit ${LIMIT:-0}"
