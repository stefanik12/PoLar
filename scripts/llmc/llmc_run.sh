#!/bin/bash
# One workload on llmc-gpu-1 (no SLURM): launch NUM_SHARDS compare_programs.py
# shards round-robin over the 8 GPUs and wait. Env: PROBLEMS OUT_DIR ROUTES_FILE
# MAX_NEW_TOKENS NUM_SHARDS EXTRA_ARGS IMMEDIATE
set -uo pipefail
cd /data/llmc-michal/PoLar
source "${VENV_DIR:-/data/llmc-michal/venvs/polar}/bin/activate"
export HF_HOME=/data/llmc-michal/hf_cache TMPDIR=/data/llmc-michal/tmp
export PYTHONPATH=/data/llmc-michal/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
NGPU=8
NUM_SHARDS="${NUM_SHARDS:-16}"
IMMEDIATE_FLAG=""; [[ "${IMMEDIATE:-0}" == "1" ]] && IMMEDIATE_FLAG="--immediate"
LIMIT_ARG=""; [[ -n "${LIMIT:-}" ]] && LIMIT_ARG="--limit ${LIMIT}"
mkdir -p "${OUT_DIR}"
pids=()
for ((s=0; s<NUM_SHARDS; s++)); do
    CUDA_VISIBLE_DEVICES=$((s % NGPU)) python compare_programs.py \
        --model_path "${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}" \
        --problems "${PROBLEMS}" --out_dir "${OUT_DIR}" \
        --routes_file "${ROUTES_FILE}" --temperature 0 \
        --max_new_tokens "${MAX_NEW_TOKENS}" ${IMMEDIATE_FLAG} ${LIMIT_ARG} ${EXTRA_ARGS:-} \
        --num_shards "${NUM_SHARDS}" --shard_id "${s}" \
        > "${OUT_DIR}/compare_shard${s}.llmc.log" 2>&1 &
    sleep "${STAGGER:-0}"  # smooth concurrent model loads
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "${status}"
