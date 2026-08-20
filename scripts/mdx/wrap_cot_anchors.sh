#!/bin/bash
# mdx SLURM launcher for branch-3 CoT anchor-state extraction.
# Prefill-only (teacher-forces already-generated CoTs), one shard per visible GPU.
#
# Everything lives under /data/IKOU/experiments/0371_aimo/PoLar -- $HOME is full.
#
# Submit (from the staged project dir):
#   P=/data/IKOU/experiments/0371_aimo/PoLar
#   PROJECT_DIR=$P HF_CACHE_DIR=$P/hf_cache \
#   RESULTS_GLOB="$P/branch3/cot_arms/results.shard*.jsonl" \
#   PROBLEMS=$P/branch3/gsm1k_branch3_cell.jsonl \
#   CACHE=$P/branch3/hs_cache_cot \
#   sbatch --output=$P/branch3/logs/%x_%j.out --error=$P/branch3/logs/%x_%j.err \
#          scripts/mdx/wrap_cot_anchors.sh
#SBATCH --job-name=0371_b3_anchors
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=360G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/IKOU/experiments/0371_aimo/PoLar}"
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${PROJECT_DIR}/hf_cache}"
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"

RESULTS_GLOB="${RESULTS_GLOB:-${PROJECT_DIR}/branch3/cot_arms/results.shard*.jsonl}"
PROBLEMS="${PROBLEMS:-${PROJECT_DIR}/branch3/gsm1k_branch3_cell.jsonl}"
CACHE="${CACHE:-${PROJECT_DIR}/branch3/hs_cache_cot}"
NUM_SHARDS="${NUM_SHARDS:-8}"
N_ANCHORS="${N_ANCHORS:-10}"
MAX_FIXING="${MAX_FIXING:-2}"
LIMIT="${LIMIT:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${HOME}/.apptainer/tmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${HOME}/.apptainer/cache}"
mkdir -p "${CACHE}" "$(dirname "${CACHE}")"

echo "PROJECT_DIR=${PROJECT_DIR} CACHE=${CACHE} NUM_SHARDS=${NUM_SHARDS}"
nvidia-smi -L || true

INNER=$(cat <<'EOS'
set -euo pipefail
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
source "${VENV_DIR}/bin/activate"

LIMIT_ARG=""; [[ -n "${LIMIT:-}" ]] && LIMIT_ARG="--limit ${LIMIT}"
pids=()
for ((i=0; i<NUM_SHARDS; i++)); do
  CUDA_VISIBLE_DEVICES="${i}" python3 extract_cot_anchors.py \
      --results_glob "${RESULTS_GLOB}" \
      --problems "${PROBLEMS}" \
      --cache "${CACHE}" \
      --n_anchors "${N_ANCHORS}" \
      --max_fixing "${MAX_FIXING}" \
      --shard_id "${i}" --num_shards "${NUM_SHARDS}" \
      ${LIMIT_ARG} ${EXTRA_ARGS} \
      > "${CACHE}/anchors_shard${i}.log" 2>&1 &
  pids+=($!)
done
status=0
for ((i=0; i<${#pids[@]}; i++)); do
  wait "${pids[$i]}" || { echo "ERROR: anchor shard ${i} failed (see ${CACHE}/anchors_shard${i}.log)"; status=1; }
done
echo "== all anchor shards done (status=${status}) =="
exit ${status}
EOS
)

apptainer exec --nv --bind /data \
    --env PROJECT_DIR="${PROJECT_DIR}" \
    --env VENV_DIR="${VENV_DIR}" \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    --env RESULTS_GLOB="${RESULTS_GLOB}" \
    --env PROBLEMS="${PROBLEMS}" \
    --env CACHE="${CACHE}" \
    --env NUM_SHARDS="${NUM_SHARDS}" \
    --env N_ANCHORS="${N_ANCHORS}" \
    --env MAX_FIXING="${MAX_FIXING}" \
    --env LIMIT="${LIMIT}" \
    --env EXTRA_ARGS="${EXTRA_ARGS}" \
    --pwd "${PROJECT_DIR}" \
    "${SIF}" \
    /bin/bash -c "${INNER}"
