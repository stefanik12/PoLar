#!/bin/bash
# Single-GPU GSM1k feature extractor. Pick extractor via WHICH={geom,grad,orbits}.
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=6:00:00
#SBATCH --output=/home/xstefan3/polar_out/logs/%x_%j.out
#SBATCH --error=/home/xstefan3/polar_out/logs/%x_%j.err
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${HOME}/PoLar}"
VENV_DIR="${HOME}/polar-venvs/mcts312"
SIF="/data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif"
SCAN="${HOME}/polar_out/reverse_pairs_scan_gsm1k.json"
SUP="${HOME}/polar_out/gsm1k_deep/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"
PER_DIR="${PER_DIR:-1000}"
case "${WHICH}" in
  geom)   CMD="python extract_flip_geometry.py --scan ${SCAN} --supervisions ${SUP} --out ${HOME}/polar_out/flip_geometry_gsm1k.json --cache ${HOME}/polar_out/hs_cache_gsm1k --per_dir ${PER_DIR}" ;;
  grad)   CMD="python extract_grad_uncertainty.py --scan ${SCAN} --supervisions ${SUP} --out ${HOME}/polar_out/grad_uncertainty_gsm1k.json --per_dir ${PER_DIR}" ;;
  orbits) CMD="python extract_loop_orbits.py --scan ${SCAN} --supervisions ${SUP} --out ${HOME}/polar_out/loop_orbits_gsm1k.json --cache ${HOME}/polar_out/hs_cache_orbits_gsm1k --per_dir ${PER_DIR}" ;;
  *) echo "set WHICH={geom,grad,orbits}"; exit 1 ;;
esac
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp"; export APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}" "${HOME}/polar_out/logs"
echo "WHICH=${WHICH} CMD=${CMD}"; nvidia-smi || true
apptainer exec --nv --bind /data \
  --env HF_HOME="${HOME}/.cache/huggingface" --env HF_HUB_OFFLINE=1 \
  --env PYTHONPATH="${PROJECT_DIR}" --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
  --pwd "${PROJECT_DIR}" "${SIF}" \
  /bin/bash -c "source ${VENV_DIR}/bin/activate && ${CMD}"
