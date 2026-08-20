#!/bin/bash
# HOME-based launcher for JMO/JJMO MCTS (the /data lustre quota is blocked, so
# everything — logs, venv, HF cache, outputs — lives under $HOME). Thin wrapper
# around scripts/mdx/generate_mcts.sh (the inner container script).
#
# Submit e.g.:
#   sbatch --job-name=jmo_base scripts/mdx/wrap_jmo.sh   # with env overrides below
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=/home/xstefan3/polar_out/logs/%x_%j.out
#SBATCH --error=/home/xstefan3/polar_out/logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"
MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"

export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"
export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HF_CACHE_DIR}" \
         "${HOME}/polar_out/logs" "${HOME}/tmp"

INNER="${PROJECT_DIR}/scripts/mdx/generate_mcts.sh"
chmod +x "${INNER}"
echo "PROJECT_DIR=${PROJECT_DIR} | DATA_ROOT=${DATA_ROOT:-?} | PROBLEMS=${PROBLEMS:-?}"
echo "GPUs on node: ${SLURM_GPUS_ON_NODE:-unknown}"; nvidia-smi || true

apptainer exec --nv \
    --bind /data \
    --env PROJECT_DIR="${PROJECT_DIR}" \
    --env VENV_DIR="${VENV_DIR}" \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    --env MODEL_PATH="${MODEL_PATH}" \
    --env NUM_SHARDS="${NUM_SHARDS:-8}" \
    --env NUM_ROLLOUTS="${NUM_ROLLOUTS:-64}" \
    --env MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}" \
    --env TEMPERATURE="${TEMPERATURE:-0.6}" \
    --env TOP_P="${TOP_P:-0.95}" \
    --env SEED="${SEED:-42}" \
    --env PROBLEMS="${PROBLEMS:-data/jmo_jjmo.jsonl}" \
    --env DATA_ROOT="${DATA_ROOT:-${HOME}/polar_out/jmo_run}" \
    --env TARGET_DIFF="${TARGET_DIFF:-1}" \
    --env LIMIT="${LIMIT:-}" \
    --env EXTRA_ARGS="${EXTRA_ARGS:-}" \
    --pwd "${PROJECT_DIR}" \
    "${SIF}" \
    /bin/bash "${INNER}" "$@"
