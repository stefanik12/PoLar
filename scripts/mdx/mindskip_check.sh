#!/bin/bash
# MindSkip sanity: control arms (gating off) + lambda=0.001 arms for ds/q3.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/mindskip_status.txt
log(){ echo "$(date +%m%d-%H:%M) [mskchk] $1" >> $S; }
run_one(){ # OUT MODEL SCAFFOLD GPUa GPUb EXTRA...
  local OUT=$1 MODEL=$2 SC=$3 GA=$4 GB=$5; shift 5
  mkdir -p $O/$OUT
  for i in 0 1; do
    g=$([ $i -eq 0 ] && echo $GA || echo $GB)
    CUDA_VISIBLE_DEVICES=$g python scripts/baselines/eval_mindskip.py \
      --model_path "$MODEL" --out_dir $O/$OUT --scaffold $SC \
      --exact_match --pred_confidence "$@" \
      --num_shards 2 --shard_id $i > $O/$OUT/s$i.log 2>&1 &
  done
  wait
  log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
}
run_one mskchk_ds_ctrl deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 0 1 --no_mindskip --temperature 0.6 --top_p 0.95 &
run_one mskchk_q3_ctrl Qwen/Qwen3-8B qwen3 2 3 --no_mindskip --temperature 0.7 --top_p 0.8 --top_k 20 &
run_one mskchk_ds_l001 deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 4 5 --routers $O/mindskip/ds_l0.001/routers.pt --temperature 0.6 --top_p 0.95 &
run_one mskchk_q3_l001 Qwen/Qwen3-8B qwen3 6 7 --routers $O/mindskip/q3_l0.001/routers.pt --temperature 0.7 --top_p 0.8 --top_k 20 &
wait
log "MSK_CHECK_DONE"
