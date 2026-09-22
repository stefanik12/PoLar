#!/bin/bash
# Third-node lane: Dr.LLM labels for min3 + q35, relocated from llmc-gpu-2
# (resumes from transferred per-question ckpts). Adapts to allocated GPU count,
# 2 workers/GPU, quota_scale 0.5 -- identical flags to the gpu-2 launch so the
# ckpt meta-check passes and replay is exact.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/drllm_status.txt
log(){ echo "$(date +%m%d-%H:%M) [drllm-n3] $1" >> $S; }
NG=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}; NG=${NG:-8}
log "third node up with $NG GPUs"
run_model(){ # TAG MODEL SCAFFOLD FI FIRSTGPU NGPU
  local TAG=$1 M=$2 SC=$3 FI=$4 G0=$5 NGP=$6
  mkdir -p $O/drllm_labels_$TAG
  for i in 0 1; do                       # 2 shards, matching the gpu-2 ckpt layout
    local g=$(( G0 + (i % NGP) ))
    CUDA_VISIBLE_DEVICES=$g python scripts/baselines/drllm/label_gen.py \
      --model_path "$M" --out_dir $O/drllm_labels_$TAG --scaffold $SC \
      --force_instruct $FI --num_simulations 50 --quota_scale 0.5 \
      --shard $i --num_shards 2 >> $O/drllm_labels_$TAG/shard$i.log 2>&1 &
  done
}
if [ "$NG" -ge 4 ]; then
  H=$((NG / 2))
  run_model min3 mistralai/Ministral-3-8B-Reasoning-2512 ministral3 instruct 0 $H
  run_model q35 Qwen/Qwen3.5-9B qwen3_5 auto $H $H
else
  # 2-GPU allocation: min3 only, one shard per GPU (two 8B instances on one
  # 40GB A100 would OOM); q35 stays on llmc-gpu-2
  log "small allocation ($NG GPUs): min3 only, 1 shard/GPU"
  run_model min3 mistralai/Ministral-3-8B-Reasoning-2512 ministral3 instruct 0 $NG
fi
wait
for t in min3 q35; do log "$t labels: $(cat $O/drllm_labels_$t/labels.*.jsonl 2>/dev/null | wc -l) rows"; done
log "NODE3_LABELS_DONE"
