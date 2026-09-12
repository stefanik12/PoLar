#!/bin/bash
#SBATCH --job-name=0371_gm31smoke
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1:30:00
export PATH="${HOME}/.local/bin:${HOME}/apptainer-rootless/bin:${PATH}"
export APPTAINER_TMPDIR="${HOME}/.apptainer/tmp" APPTAINER_CACHEDIR="${HOME}/.apptainer/cache"
apptainer exec --nv --bind /data /data/IKOU/experiments/0296_reasoning_ablations2/vllm.sif bash -c '
set -e
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
python scripts/mdx/gm31_smoke.py
# production-code smokes: 4-item direct arm + 4-item gold-evidence, exact prod flags
python - <<PY
import json
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/gm31_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range(60))}], open("pool_gm31_full.json", "w"))
PY
POLAR_DEVICE_MAP=auto python compare_programs.py --model_path google/gemma-4-31B-it \
  --problems data/mmlu_test.jsonl --out_dir $HOME/polar_out/gm31_smoke_direct \
  --routes_file pool_gm31_full.json --max_new_tokens 120 --immediate --exact_match \
  --scaffold gemma4 --pred_confidence --temperature 1.0 --top_p 0.95 --top_k 64 \
  --num_shards 1 --shard_id 0 --limit 4
POLAR_DEVICE_MAP=auto python compare_programs.py --model_path google/gemma-4-31B-it \
  --problems data/mmlu_fit.jsonl --out_dir $HOME/polar_out/gm31_smoke_ev \
  --routes_file pool_gm31_full.json --route_map data/gm31_idmap.json \
  --max_new_tokens 16 --immediate --exact_match --scaffold gemma4 --gold_evidence \
  --num_shards 1 --shard_id 0 --limit 4
echo "== direct rows =="; cat $HOME/polar_out/gm31_smoke_direct/results.shard0.jsonl
echo "== evidence rows =="; cat $HOME/polar_out/gm31_smoke_ev/results.shard0.jsonl
' > $HOME/polar_out/gm31_smoke.out 2>&1
