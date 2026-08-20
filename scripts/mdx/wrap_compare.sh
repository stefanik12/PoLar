#!/bin/bash
# mdx SLURM launcher for the single-shot full-vs-skip-vs-loop comparison.
# Everything lives under $HOME (the /data lustre is quota-exhausted).
#
# Submit (from $HOME/PoLar):
#   sbatch --output=$HOME/polar_out/logs/%x_%j.out \
#          --error=$HOME/polar_out/logs/%x_%j.err \
#          scripts/mdx/wrap_compare.sh
#SBATCH --job-name=0371_polar_compare
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
OUT_DIR="${OUT_DIR:-${HOME}/polar_out/compare}"

export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"
export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${OUT_DIR}" "${HOME}/polar_out/logs"

INNER="${PROJECT_DIR}/scripts/mdx/compare_inner.sh"
chmod +x "${INNER}"

echo "PROJECT_DIR=${PROJECT_DIR} OUT_DIR=${OUT_DIR} SIF=${SIF}"
nvidia-smi || true

apptainer exec --nv \
    --bind /data \
    --env PROJECT_DIR="${PROJECT_DIR}" \
    --env VENV_DIR="${VENV_DIR}" \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    --env MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}" \
    --env PROBLEMS="${PROBLEMS:-data/aimo-2026-reference.jsonl}" \
    --env OUT_DIR="${OUT_DIR}" \
    --env NUM_SHARDS="${NUM_SHARDS:-8}" \
    --env SHARD_OFFSET="${SHARD_OFFSET:-0}" \
    --env SHARD_COUNT="${SHARD_COUNT:-${NUM_SHARDS:-8}}" \
    --env K="${K:-8}" \
    --env ARMS="${ARMS:-full,skip,loop}" \
    --env MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}" \
    --env TEMPERATURE="${TEMPERATURE:-0.6}" \
    --env IMMEDIATE="${IMMEDIATE:-0}" \
    --env LIMIT="${LIMIT:-}" \
    --env ROUTES_FILE="${ROUTES_FILE:-}" \
    --env EXTRA_ARGS="${EXTRA_ARGS:-}" \
    --pwd "${PROJECT_DIR}" \
    "${SIF}" \
    /bin/bash "${INNER}"
