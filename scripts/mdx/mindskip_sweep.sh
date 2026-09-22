#!/bin/bash
# MindSkip lambda sweep on mdx: 5 models x 3 lambdas, unit queue over 8 GPUs.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/mindskip_status.txt
log(){ echo "$(date +%m%d-%H:%M) [msk] $1" >> $S; }
until grep -q ALL_MODELS_DONE $O/dl_baselines.log 2>/dev/null; do log "waiting for model downloads"; sleep 300; done
MODELS="ds:deepseek-ai/DeepSeek-R1-Distill-Qwen-7B lm8:meta-llama/Llama-3.1-8B-Instruct min3:mistralai/Ministral-3-8B-Reasoning-2512 q3:Qwen/Qwen3-8B q35:Qwen/Qwen3.5-9B"
Q=$HOME/tmp/msk_units.txt; LK=$Q.lock
: > $Q
for ml in $MODELS; do for L in 0.001 0.01 0.1; do echo "$ml $L" >> $Q; done; done
worker(){
  while :; do
    unit=$(flock $LK -c "head -1 $Q 2>/dev/null; sed -i '1d' $Q 2>/dev/null")
    [ -z "$unit" ] && break
    set -- $unit; IFS=: read tag model <<< "$1"; L=$2
    OUT=$O/mindskip/${tag}_l${L}
    [ -f $OUT/routers.pt ] && { log "$tag l$L already done"; continue; }
    mkdir -p $OUT
    python scripts/baselines/train_mindskip.py \
      --model_path "$model" --data data/calib_mixed5000.jsonl --lambda $L \
      --gradient_checkpointing --out $OUT > $OUT/train.log 2>&1 \
      && log "$tag l$L DONE ($(python -c "import json;r=json.load(open('$OUT/val_report.json'));print(f\"valCE {r.get('val_loss'):.3f} cap {r.get('mean_capacity'):.2f}\")" 2>/dev/null))" \
      || log "$tag l$L FAILED"
  done
}
for g in 0 1 2 3 4 5 6 7; do ( export CUDA_VISIBLE_DEVICES=$g; worker ) & done
wait
log "MINDSKIP_SWEEP_DONE"
