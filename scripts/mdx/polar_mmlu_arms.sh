#!/bin/bash
# PoLar-paper baseline: zero-shot MMLU arms for the trained predictors (ds, lm8).
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
O=$HOME/polar_out; S=$O/polar_status.txt
log(){ echo "$(date +%m%d-%H:%M) [polar-mmlu] $1" >> $S; }
NG=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}; NG=${NG:-2}
run(){ # TAG MODEL SCAFFOLD CKPT GPU
  local TAG=$1 M=$2 SC=$3 CK=$4 G=$5
  [ -f "$CK" ] || { log "$TAG: checkpoint missing"; return 1; }
  mkdir -p $O/polararm_$TAG
  CUDA_VISIBLE_DEVICES=$G python scripts/baselines/polar_eval_mmlu.py \
    --model_path "$M" --checkpoint_path "$CK" --scaffold $SC \
    --out_dir $O/polararm_$TAG --problems data/mmlu_test.jsonl \
    > $O/polararm_$TAG/run.log 2>&1 \
    && log "$TAG arm done: $(cat $O/polararm_$TAG/results.shard*.jsonl 2>/dev/null | wc -l) rows" \
    || log "$TAG arm FAILED: $(tail -2 $O/polararm_$TAG/run.log | head -1)"
}
CK_DS=$(ls $O/polar_ckpt_ds/polar/all_diffs/*.pt 2>/dev/null | head -1)
CK_LM8=$(ls $O/polar_ckpt_lm8/polar/all_diffs/*.pt 2>/dev/null | head -1)
run ds deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1 "$CK_DS" 0 &
run lm8 meta-llama/Llama-3.1-8B-Instruct plain "$CK_LM8" $((NG > 1 ? 1 : 0)) &
wait
log "POLAR_MMLU_ARMS_DONE"
