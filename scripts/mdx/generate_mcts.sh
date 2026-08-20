#!/bin/bash
# =============================================================================
# Inner script, run INSIDE the apptainer (vllm.sif) container by
# wrap_generate_mcts.sh.
#
# The container ships python3.12 but its torch is built for cu130, while the
# mdx GPU nodes run an older NVIDIA driver (535.x / CUDA 12.2). So we build an
# ISOLATED venv (no --system-site-packages) on the container python and install
# the repo's pinned torch==2.7.1 (cu118 wheel, driver-compatible) plus the
# transformers==4.52.4 that the layer-path monkeypatch in
# llm_depth_router/patches/qwen2.py targets.
#
# Launches one MCTS process per GPU (data-parallel over problems) and merges
# the shard outputs into merged_mcts_samples.json.
# =============================================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

# venv lives OFF the (full) /data lustre, on $HOME by default.
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"

MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
PROBLEMS="${PROBLEMS:-data/aimo-2026-reference.jsonl}"
DATA_ROOT="${DATA_ROOT:-./data}"
TARGET_DIFF="${TARGET_DIFF:-1}"
NUM_SHARDS="${NUM_SHARDS:-8}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32768}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
SEED="${SEED:-42}"
LIMIT="${LIMIT:-}"                 # optional: only first N problems (smoke tests)
EXTRA_ARGS="${EXTRA_ARGS:-}"       # optional: extra flags forwarded to generate_mcts.py

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Node root fs / container /tmp is tiny (~2GB); keep pip temp+cache on $HOME.
export TMPDIR="${TMPDIR:-${HOME}/tmp}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${HOME}/.cache/pip}"
mkdir -p "${TMPDIR}" "${PIP_CACHE_DIR}"

echo "== container python =="
python3 -c "import sys; print(sys.version.split()[0])"

# --- isolated venv with the pinned deps (created once, reused after) ----------
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "== creating isolated venv at ${VENV_DIR} =="
    mkdir -p "$(dirname "${VENV_DIR}")"
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --no-cache-dir --upgrade pip
    echo "== installing pinned torch (cu118, driver-compatible) =="
    "${VENV_DIR}/bin/pip" install --no-cache-dir "torch==2.7.1" --index-url "${TORCH_INDEX_URL}"
    echo "== installing pinned deps (transformers==4.52.4 etc.) into venv =="
    "${VENV_DIR}/bin/pip" install --no-cache-dir \
        "transformers==4.52.4" "tokenizers==0.21.4" "accelerate==1.12.0" \
        "numpy==2.2.6" "safetensors==0.5.0" "huggingface-hub==0.36.2" \
        "sympy==1.14.0" "antlr4-python3-runtime==4.11.0" "Pebble==5.1.0" \
        "sentencepiece==0.2.0" "tiktoken==0.7.0" "tqdm==4.67.3"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -c "import transformers,torch; print('venv transformers', transformers.__version__, '| torch', torch.__version__)"

NGPU_T="$(python -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${NGPU_T}" -lt 1 ]]; then
    echo "ERROR: no visible CUDA GPUs inside the container (did you pass --nv and --gpus?)." >&2
    exit 1
fi
# Respect SLURM's GPU allocation (specific physical ids when we don't own the whole node).
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
    GPU_IDS=(); for ((g=0; g<NGPU_T; g++)); do GPU_IDS+=("$g"); done
fi
NGPU="${#GPU_IDS[@]}"
echo "== launching ${NUM_SHARDS} shard(s) across ${NGPU} visible GPU(s) [ids: ${GPU_IDS[*]}] =="

limit_arg=()
[[ -n "${LIMIT}" ]] && limit_arg=(--limit "${LIMIT}")

pids=()
for ((s=0; s<NUM_SHARDS; s++)); do
    gpu="${GPU_IDS[$(( s % NGPU ))]}"
    echo "  shard ${s} -> GPU ${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" python generate_mcts.py \
        --model_path "${MODEL_PATH}" \
        --problems "${PROBLEMS}" \
        --data_root "${DATA_ROOT}" \
        --target_diff "${TARGET_DIFF}" \
        --num_rollouts "${NUM_ROLLOUTS}" \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --temperature "${TEMPERATURE}" \
        --top_p "${TOP_P}" \
        --seed "${SEED}" \
        --num_shards "${NUM_SHARDS}" \
        --shard_id "${s}" \
        --device cuda \
        "${limit_arg[@]}" ${EXTRA_ARGS} \
        > "mcts_shard${s}.log" 2>&1 &
    pids+=("$!")
done

status=0
for ((s=0; s<NUM_SHARDS; s++)); do
    if ! wait "${pids[$s]}"; then
        echo "ERROR: shard ${s} failed (see mcts_shard${s}.log)"
        status=1
    fi
done

if [[ "${NUM_SHARDS}" -gt 1 ]]; then
    echo "== merging shards =="
    python generate_mcts.py \
        --model_path "${MODEL_PATH}" \
        --data_root "${DATA_ROOT}" \
        --target_diff "${TARGET_DIFF}" \
        --merge
fi

exit "${status}"
