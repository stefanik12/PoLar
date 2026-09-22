#!/bin/bash
# Dr.LLM MCTS label generation on mdx: ds/lm8/q3, sharded over 8 GPUs.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/drllm_status.txt
log(){ echo "$(date +%m%d-%H:%M) [drllm] $1" >> $S; }
until grep -q DATA_ALL_DONE $O/dl_data.log 2>/dev/null; do log "waiting for datasets"; sleep 300; done
# CONCURRENT across models (was sequential): ds+lm8+q3 share the 8 GPUs, 2-3 shards
# each, so all three finish together instead of one-after-another. quota_scale 0.5.
run_model(){ # TAG MODEL SCAFFOLD FORCE GPU_LIST
  local TAG=$1 MODEL=$2 SC=$3 FI=$4; shift 4
  local GS=("$@"); local N=${#GS[@]}
  mkdir -p $O/drllm_labels_$TAG
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=${GS[i]} python scripts/baselines/drllm/label_gen.py \
      --model_path "$MODEL" --out_dir $O/drllm_labels_$TAG \
      --scaffold $SC --force_instruct $FI --num_simulations 50 --quota_scale 0.5 \
      --shard $i --num_shards $N >> $O/drllm_labels_$TAG/shard$i.log 2>&1 &
  done
}
# 2 workers per GPU (measured ~84% util, 15/40GB) -> 16 workers over 8 GPUs
run_model ds deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 instruct 0 1 2 0 1 2
run_model lm8 meta-llama/Llama-3.1-8B-Instruct none auto 3 4 5 3 4 5
run_model q3 Qwen/Qwen3-8B qwen3 auto 6 7 6 7
wait
for t in ds lm8 q3; do log "$t labels: $(cat $O/drllm_labels_$t/labels.*.jsonl 2>/dev/null | wc -l) rows"; done
log "DRLLM_LABELS_MDX_DONE"
