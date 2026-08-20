#!/bin/bash
# =============================================================================
# mdx (llm-jp) SLURM launcher for offline MCTS discovery of PoLar layer programs.
#
# Runs the inner script inside the vllm apptainer image (torch+CUDA); the pinned
# transformers==4.52.4 is installed into a venv layered on the container python
# (see scripts/mdx/generate_mcts.sh).
#
# Submit with:  sbatch scripts/mdx/wrap_generate_mcts.sh
# Smoke test:   LIMIT=1 NUM_SHARDS=1 NUM_ROLLOUTS=2 MAX_NEW_TOKENS=512 \
#                 sbatch --gpus-per-node=1 --cpus-per-task=8 --mem=48G \
#                 scripts/mdx/wrap_generate_mcts.sh
# Override any variable below via the environment. mdx GPU nodes have no
# internet, so MODEL_PATH must point at a local dir and HF_HUB_OFFLINE=1.
# =============================================================================
#SBATCH --job-name=0371_polar_mcts
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=/data/IKOU/experiments/0371_aimo/logs/%x_%j.out
#SBATCH --error=/data/IKOU/experiments/0371_aimo/logs/%x_%j.err

set -euo pipefail

# --- Paths (mdx / IKOU layout) ----------------------------------------------
PROJECT_HOME="${PROJECT_HOME:-/data/IKOU/experiments/0371_aimo}"
PROJECT_DIR="${PROJECT_DIR:-${PROJECT_HOME}/PoLar}"
# HF cache goes on $HOME: /data (lustre /fast) is full, so model weights must
# NOT be downloaded there.
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
# venv (pinned transformers) also on $HOME for the same reason.
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
# torch+CUDA container (apptainer image already built under 0296).
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
# mdx GPU nodes have no internet, so the model must already be in the HF cache
# (pre-download on the login node) and HF_HUB_OFFLINE=1. Using the HF id (not a
# local dir) keeps the output under the canonical
# data/<model_id>/dart-math-diff-N/ layout that run_polar.py consumes.
MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"

# --- apptainer (rootless) env ------------------------------------------------
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"
export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HF_CACHE_DIR}" \
         "${PROJECT_HOME}/logs" "$(dirname "${VENV_DIR}")"

INNER="${PROJECT_DIR}/scripts/mdx/generate_mcts.sh"
chmod +x "${INNER}"

echo "PROJECT_DIR=${PROJECT_DIR}"
echo "HF_CACHE_DIR=${HF_CACHE_DIR}"
echo "VENV_DIR=${VENV_DIR}"
echo "SIF=${SIF}"
echo "GPUs on node: ${SLURM_GPUS_ON_NODE:-unknown}"
nvidia-smi || true

# --nv exposes the GPUs; /data is not auto-bound by apptainer, so bind it
# explicitly (covers PROJECT_DIR, SIF and any /data paths). $HOME is auto-bound.
apptainer exec --nv \
    --bind /data \
    --env PROJECT_DIR="${PROJECT_DIR}" \
    --env VENV_DIR="${VENV_DIR}" \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    --env MODEL_PATH="${MODEL_PATH}" \
    --env NUM_SHARDS="${NUM_SHARDS:-8}" \
    --env NUM_ROLLOUTS="${NUM_ROLLOUTS:-64}" \
    --env MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32768}" \
    --env TEMPERATURE="${TEMPERATURE:-0.6}" \
    --env TOP_P="${TOP_P:-0.95}" \
    --env SEED="${SEED:-42}" \
    --env PROBLEMS="${PROBLEMS:-data/aimo-2026-reference.jsonl}" \
    --env DATA_ROOT="${DATA_ROOT:-./data}" \
    --env TARGET_DIFF="${TARGET_DIFF:-1}" \
    --env LIMIT="${LIMIT:-}" \
    --env EXTRA_ARGS="${EXTRA_ARGS:-}" \
    --pwd "${PROJECT_DIR}" \
    "${SIF}" \
    /bin/bash "${INNER}" "$@"
