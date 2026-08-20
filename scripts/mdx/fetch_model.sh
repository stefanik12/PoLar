#!/bin/bash
# Re-download the base model into the HF cache. Run on the mdx LOGIN node -- compute
# nodes have no internet, so the cache must be warm before any job starts.
#
# The cache lives on /data (per project convention: large files go to
# /data/IKOU/experiments/0371_aimo/PoLar/), not $HOME, which is a shared 5.8T
# filesystem that runs at 100% and gets swept.
#
#   bash scripts/mdx/fetch_model.sh [model_id]
#
# NB: set HF_HOME only -- never HF_HUB_CACHE=$HF_HOME, since the real cache is
# $HF_HOME/hub and lookups then miss with a confusing OSError.
set -euo pipefail

MODEL="${1:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/data/IKOU/experiments/0371_aimo/PoLar/hf_cache}"
VENV_DIR="${VENV_DIR:-${HOME}/polar-venvs/mcts312}"
SIF="${SIF:-/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif}"

export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"
export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HF_CACHE_DIR}"

echo "[fetch] model=${MODEL}"
echo "[fetch] HF_HOME=${HF_CACHE_DIR}"
df -h "${HF_CACHE_DIR}" | tail -1

apptainer exec --bind /data \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE=0 \
    --env HF_HUB_ENABLE_HF_TRANSFER=0 \
    "${SIF}" \
    /bin/bash -c "source ${VENV_DIR}/bin/activate && python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    os.environ.get('MODEL_ID', '${MODEL}'),
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*'],
    max_workers=8,
)
print('[fetch] snapshot at', p)
import os as _o
n = sum(len(f) for _, _, f in _o.walk(p))
print('[fetch] files:', n)
PY"

echo "[fetch] done. Pass HF_CACHE_DIR=${HF_CACHE_DIR} to the wrap_*.sh launchers."
