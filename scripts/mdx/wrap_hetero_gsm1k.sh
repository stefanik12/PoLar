#!/bin/bash
# GSM1k hetero-pair generation (skip-path loop counterfactuals, GPU re-eval). One shard/GPU.
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/home/xstefan3/polar_out/logs/%x_%j.out
#SBATCH --error=/home/xstefan3/polar_out/logs/%x_%j.err
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"; VENV_DIR="${HOME}/polar-venvs/mcts312"
SIF="/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif"
SUP="${HOME}/polar_out/gsm1k_deep/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"; export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HOME}/polar_out/logs"
NS="${NUM_SHARDS:-8}"; SH="${SHARD:-0}"
apptainer exec --nv --bind /data \
  --env HF_HOME="${HOME}/.cache/huggingface" --env HF_HUB_OFFLINE=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env PYTHONPATH="${PROJECT_DIR}" \
  --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
  --pwd "${PROJECT_DIR}" "${SIF}" \
  /bin/bash -c "source ${VENV_DIR}/bin/activate && python extract_hetero_pairs.py \
     --supervisions ${SUP} --out ${HOME}/polar_out/hetero_pairs_gsm1k.shard${SH}.json \
     --cache ${HOME}/polar_out/hs_cache_hetero_gsm1k \
     --num_shards ${NS} --shard ${SH} --min_skip ${MIN_SKIP:-1} --max_eval ${MAX_EVAL:-80000}"
