#!/bin/bash
# PoLar-paper pools on mdx (BUDGET-REDUCED: 200 q/diff x 100 rollouts = ~100k evals/model;
# paper-aligned would be 6607 q x 200 rollouts -- budget stated in the writeup).
# DS-7B + Llama-3.1-8B, 8-way sharded.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
# adapt to whatever GPUs SLURM actually gave us (lets the job land on a partially
# free node instead of waiting for a fully idle one); 2 workers per GPU
NG=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}
NG=${NG:-8}; NW=$((NG * 2))
DR=/data/IKOU/experiments/0371_aimo/polar_data
PR=/data/IKOU/experiments/0371_aimo/polar_pools
O=$HOME/polar_out; S=$O/polar_status.txt
log(){ echo "$(date +%m%d-%H:%M) [polar-mdx] $1" >> $S; }
one_model(){ # TAG MODEL SCAFFOLD
  local TAG=$1 MODEL=$2 SC=$3
  for d in 1 2 3 4 5; do
    P=$DR/$MODEL/dart-math-diff-$d/problems.jsonl
    [ -f "$P" ] || { log "$TAG d$d missing"; continue; }
    for w in $(seq 0 $((NW-1))); do
      g=$((w % NG))   # 2 workers per GPU: ~84% util and 15/40GB leaves room
      CUDA_VISIBLE_DEVICES=$g python generate_mcts.py --model_path "$MODEL" \
        --problems "$P" --data_root $PR/$TAG --target_diff $d \
        --num_rollouts 100 --p_skip 0.12 --p_loop 0.15 --max_k 4 --max_r 4 \
        --length_penalty 0.2 --temperature 0 --max_new_tokens 32 --immediate \
        --scaffold $SC --shard_id $w --num_shards $NW --limit 200 \
        > $O/polar_${TAG}_d${d}_s${w}.log 2>&1 &
    done
    wait
    log "$TAG d$d done"
  done
  log "$TAG POOLS_DONE"
}
one_model ds deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1
one_model lm8 meta-llama/Llama-3.1-8B-Instruct plain
log "MDX_POOLS_ALL_DONE"
