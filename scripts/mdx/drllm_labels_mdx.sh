#!/bin/bash
# Dr.LLM MCTS label generation on mdx: ds/lm8/q3, sharded over 8 GPUs.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/drllm_status.txt
log(){ echo "$(date +%m%d-%H:%M) [drllm] $1" >> $S; }
until grep -q DATA_ALL_DONE $O/dl_data.log 2>/dev/null; do log "waiting for datasets"; sleep 300; done
run_model(){ # TAG MODEL SCAFFOLD FORCE
  local TAG=$1 MODEL=$2 SC=$3 FI=$4
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g python scripts/baselines/drllm/label_gen.py \
      --model_path "$MODEL" --out_dir $O/drllm_labels_$TAG \
      --scaffold $SC --force_instruct $FI --num_simulations 50 \
      --shard $g --num_shards 8 > $O/drllm_labels_$TAG/shard$g.log 2>&1 &
  done
  wait
  log "$TAG labels done: $(cat $O/drllm_labels_$TAG/labels.*.jsonl 2>/dev/null | wc -l) rows"
}
for spec in "ds deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 instruct" \
            "lm8 meta-llama/Llama-3.1-8B-Instruct none auto" \
            "q3 Qwen/Qwen3-8B qwen3 auto"; do
  set -- $spec; mkdir -p $O/drllm_labels_$1
  run_model $1 $2 $3 $4
done
log "DRLLM_LABELS_MDX_DONE"
