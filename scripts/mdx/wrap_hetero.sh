#!/bin/bash
#SBATCH --job-name=0371_hetero
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"; VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"; SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
B="${HOME}/polar_out/mcts_gsm8k_train_direct/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
B2="${HOME}/polar_out/mcts_gsm8k_direct/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
B3="${HOME}/polar_out/mcts_gsm8k_deep/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"; export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HOME}/polar_out/logs"
NS="${NUM_SHARDS:-4}"; SH="${SHARD:-0}"
apptainer exec --nv --bind /data \
  --env HF_HOME="${HF_CACHE_DIR}" --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env PYTHONPATH="${PROJECT_DIR}" --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
  --pwd "${PROJECT_DIR}" "${SIF}" \
  /bin/bash -c "source ${VENV_DIR}/bin/activate && python extract_hetero_pairs.py \
     --supervisions ${B} ${B2} ${B3} --out ${HOME}/polar_out/hetero_pairs.shard${SH}.json \
     --num_shards ${NS} --shard ${SH} --min_skip ${MIN_SKIP:-1} --max_eval ${MAX_EVAL:-80000}"
