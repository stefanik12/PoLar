#!/bin/bash
# MindSkip MMLU arms on mdx: 5 models x selected lambda=0.1 routers, card sampling per family.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/mindskip_status.txt
log(){ echo "$(date +%m%d-%H:%M) [mskeval] $1" >> $S; }
run_eval(){ # TAG MODEL SCAFFOLD GPUa GPUb SAMP...
  local TAG=$1 MODEL=$2 SC=$3 GA=$4 GB=$5; shift 5
  mkdir -p $O/mskarm_$TAG
  for i in 0 1; do
    g=$([ $i -eq 0 ] && echo $GA || echo $GB)
    CUDA_VISIBLE_DEVICES=$g python scripts/baselines/eval_mindskip.py \
      --model_path "$MODEL" --routers $O/mindskip/${TAG}_l0.1/routers.pt \
      --out_dir $O/mskarm_$TAG --scaffold $SC --exact_match --pred_confidence "$@" \
      --num_shards 2 --shard_id $i > $O/mskarm_$TAG/s$i.log 2>&1 &
  done
  wait
  log "mskarm_$TAG done: $(cat $O/mskarm_$TAG/results.shard*.jsonl 2>/dev/null | wc -l) rows"
}
run_eval ds  deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 0 1 --temperature 0.6 --top_p 0.95 &
run_eval lm8 meta-llama/Llama-3.1-8B-Instruct plain 2 3 --temperature 0.6 --top_p 0.9 --system_prompt "Answer with the exact text of the correct answer option, copied verbatim. Never answer with just the option letter and never paraphrase the option." &
run_eval q3  Qwen/Qwen3-8B qwen3 4 5 --temperature 0.7 --top_p 0.8 --top_k 20 &
wait
run_eval min3 mistralai/Ministral-3-8B-Reasoning-2512 ministral3_sys 0 1 --temperature 0.7 --top_p 0.95 --system_prompt "You are a helpful assistant. Answer the question directly and concisely with the final answer only. Do not show your reasoning." &
run_eval q35 Qwen/Qwen3.5-9B qwen3 2 3 --temperature 0.7 --top_p 0.8 --top_k 20 &
wait
log "MSK_EVAL_ALL_DONE"
