#!/bin/bash
# Inner script (runs inside vllm.sif) for the full-vs-skip-vs-loop single-shot
# comparison. Launches one compare_programs.py shard per visible GPU.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
PROBLEMS="${PROBLEMS:-data/aimo-2026-reference.jsonl}"
OUT_DIR="${OUT_DIR:-${HOME}/polar_out/compare}"
NUM_SHARDS="${NUM_SHARDS:-8}"
# Optional split of one logical run across several SLURM jobs: each job launches
# shards [SHARD_OFFSET, SHARD_OFFSET+SHARD_COUNT) of the NUM_SHARDS-way work split.
# Shard ids stay globally unique, so the jobs may share an OUT_DIR safely
# (results.shard{N}.jsonl names never collide).
SHARD_OFFSET="${SHARD_OFFSET:-0}"
SHARD_COUNT="${SHARD_COUNT:-${NUM_SHARDS}}"
K="${K:-8}"
ARMS="${ARMS:-full,skip,loop}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
TEMPERATURE="${TEMPERATURE:-0.6}"
IMMEDIATE_FLAG=""
[[ "${IMMEDIATE:-0}" == "1" ]] && IMMEDIATE_FLAG="--immediate"
LIMIT_ARG=""
[[ -n "${LIMIT:-}" ]] && LIMIT_ARG="--limit ${LIMIT}"
ROUTES_ARG=""
[[ -n "${ROUTES_FILE:-}" ]] && ROUTES_ARG="--routes_file ${ROUTES_FILE}"
EXTRA_ARGS="${EXTRA_ARGS:-}"   # optional: extra flags forwarded to compare_programs.py
                               # e.g. EXTRA_ARGS="--task arc_mc --mc_consistency 3"
mkdir -p "${OUT_DIR}"

python -c "import torch;print('torch',torch.__version__,'gpus',torch.cuda.device_count())"
# Respect SLURM's GPU allocation: when we don't own the whole node,
# CUDA_VISIBLE_DEVICES lists the SPECIFIC physical GPU IDs SLURM gave us. Map each
# shard to the s-th of THOSE ids (NOT 0..N, which would collide with other jobs).
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
    NGPU_T="$(python -c 'import torch;print(torch.cuda.device_count())')"
    GPU_IDS=(); for ((g=0; g<NGPU_T; g++)); do GPU_IDS+=("$g"); done
fi
NGPU="${#GPU_IDS[@]}"
echo "== launching shards ${SHARD_OFFSET}..$((SHARD_OFFSET + SHARD_COUNT - 1)) of ${NUM_SHARDS} across ${NGPU} GPU(s) [ids: ${GPU_IDS[*]}] | k=${K} arms=${ARMS} max_new=${MAX_NEW_TOKENS} =="

pids=()
for ((i=0; i<SHARD_COUNT; i++)); do
    s=$(( SHARD_OFFSET + i ))
    gpu="${GPU_IDS[$(( i % NGPU ))]}"
    CUDA_VISIBLE_DEVICES="${gpu}" python compare_programs.py \
        --model_path "${MODEL_PATH}" \
        --problems "${PROBLEMS}" \
        --out_dir "${OUT_DIR}" \
        --k "${K}" \
        --arms "${ARMS}" \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --temperature "${TEMPERATURE}" \
        ${IMMEDIATE_FLAG} ${LIMIT_ARG} ${ROUTES_ARG} ${EXTRA_ARGS} \
        --num_shards "${NUM_SHARDS}" \
        --shard_id "${s}" \
        > "${OUT_DIR}/compare_shard${s}.log" 2>&1 &
    pids+=("$!")
done

status=0
for ((i=0; i<SHARD_COUNT; i++)); do
    s=$(( SHARD_OFFSET + i ))
    if ! wait "${pids[$i]}"; then
        echo "ERROR: compare shard ${s} failed (see ${OUT_DIR}/compare_shard${s}.log)"
        status=1
    fi
done
echo "== all compare shards done (status=${status}); results in ${OUT_DIR} =="
exit "${status}"
