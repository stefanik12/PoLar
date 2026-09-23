#!/bin/bash
# Few-shot per-domain baselines driver (llmc-gpu-2, GPUs 0-4; smollm3 ladder keeps 5-7).
# Per model: [converters dry-run] -> [needed gold_evidence passes] -> [converters final]
#  -> PoLar train+MMLU arm -> Dr.LLM features+router+MMLU arm -> MindSkip sweep+MMLU arm.
# Every stage idempotent: guarded by output existence; compare_programs resumes rows.
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/PoLar
O=$R/out; FS=$O/fs; mkdir -p $FS
S=$FS/status.txt
log(){ echo "$(date +%m%d-%H:%M) [fs] $1" >> $S; }
SYS_LM8="Answer with the exact text of the correct answer option, copied verbatim. Never answer with just the option letter and never paraphrase the option."
SYS_MIN3="You are a helpful assistant. Answer the question directly and concisely with the final answer only. Do not show your reasoning."

cfg(){ # tag -> MODEL DEPTH SEARCH SCAF SYS SAMP EVROOT CHUNK
  case $1 in
    ds)   M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B; D=28; SD=$O/mcts_ds;        SC=r1;             SYS="";         SAMP="--temperature|0.6|--top_p|0.95";              EVR=$FS; CH="";;
    lm8)  M=meta-llama/Llama-3.1-8B-Instruct;        D=32; SD=$O/lm8_mcts;       SC=plain;          SYS="$SYS_LM8"; SAMP="--temperature|0.6|--top_p|0.9";               EVR=$O;  CH="";;
    min3) M=mistralai/Ministral-3-8B-Reasoning-2512; D=34; SD=$O/min3_mcts_redo; SC=ministral3_sys; SYS="$SYS_MIN3";SAMP="--temperature|0.7|--top_p|0.95";              EVR=$FS; CH="";;
    q3)   M=Qwen/Qwen3-8B;                           D=36; SD=$O/mcts_q3;        SC=qwen3;          SYS="";         SAMP="--temperature|0.7|--top_p|0.8|--top_k|20";    EVR=$FS; CH="";;
    q35)  M=Qwen/Qwen3.5-9B;                         D=32; SD=$O/mmlu_mcts_q35;  SC=qwen3;          SYS="";         SAMP="--temperature|0.7|--top_p|0.8|--top_k|20";    EVR=$FS; CH="";;
    gm26) M=google/gemma-4-26B-A4B-it;               D=30; SD=$O/gm26_mcts;      SC=gemma4;         SYS="";         SAMP="--temperature|1.0|--top_p|0.95|--top_k|64";   EVR=$O;  CH=128;;
    gm31) M=google/gemma-4-31B-it;                   D=60; SD=$O/gm31_mcts;      SC=gemma4;         SYS="";         SAMP="--temperature|1.0|--top_p|0.95|--top_k|64";   EVR=$O;  CH="";;
  esac
}
sysarg(){ [ -n "$SYS" ] && printf -- '--system_prompt|%s' "$SYS"; }
run_cp(){ # gold_evidence pass: ROUTES MAP OUTDIR
  local RT=$1 MP=$2 OD=$3
  [ "$(cat $OD/results.shard*.jsonl 2>/dev/null | wc -l)" -ge 490 ] && return 0
  mkdir -p $OD
  local IFSOLD=$IFS SA; SA=$(sysarg); IFS='|'
  python compare_programs.py --model_path "$M" --problems data/mmlu_fit.jsonl \
    --routes_file $RT --route_map $MP --max_new_tokens 16 --immediate --exact_match \
    --scaffold $SC ${SA:+$SA} --gold_evidence --num_shards 1 --shard_id 0 \
    --out_dir $OD > $OD/run.log 2>&1
  IFS=$IFSOLD
}

pipeline(){ # TAG
  local T=$1; cfg $T
  [ -n "$CH" ] && export POLAR_EXPERT_CHUNK=$CH || unset POLAR_EXPERT_CHUNK
  local RD=$FS/polar_data/${T}_routes
  # --- converters (dry) : emit routes + needed manifests
  python scripts/baselines/fewshot/polar_fs_data.py --tag $T --search_dir $SD --ev_root $EVR \
    --fit_file data/mmlu_fit.jsonl --model_path "$M" --depth $D --out_root $FS/polar_data \
    ${IDEV:+--identity_ev_dir $IDEV} --needed_out $FS/needed_$T.json >> $S 2>&1
  # --- needed passes
  local NEED; NEED=$(python -c "
import json; m=json.load(open('$FS/needed_$T.json')); print(' '.join(str(x) for x in m.get('$T',[])))")
  for k in $NEED; do
    if [ "$k" = "identity" ]; then
      run_cp $RD/${T}_full_pool.json $RD/${T}_idmap.json $FS/${T}_ev_ident
    else
      run_cp $RD/${T}_cand_routes.json $RD/${T}_k${k}map.json $FS/${T}_ev_k$k
    fi
  done
  log "$T passes done (needed: ${NEED:-none})"
  # --- converters (final)
  local IDEVARG=""
  [ -d $FS/${T}_ev_ident ] && IDEVARG="--identity_ev_dir $FS/${T}_ev_ident"
  python scripts/baselines/fewshot/polar_fs_data.py --tag $T --search_dir $SD --ev_root $EVR \
    --fit_file data/mmlu_fit.jsonl --model_path "$M" --depth $D --out_root $FS/polar_data \
    $IDEVARG --needed_out $FS/needed_$T.json >> $S 2>&1
  python scripts/baselines/fewshot/drllm_fs_labels.py --tag $T --search_dir $SD --ev_root $EVR \
    --fit_file data/mmlu_fit.jsonl --model_path "$M" --depth $D --out_dir $FS/drllm_$T \
    ${IDEVARG:+--id_ev_dir $FS/${T}_ev_ident} >> $S 2>&1
  # --- PoLar train + arm
  local CK
  CK=$(find $FS/polar_ckpt_$T -name "*.pt" 2>/dev/null | head -1)
  # a saved .pt is the real success signal: run_polar's POST-train in-distribution
  # eval may crash (Gemma MoE OOM / tf5 quirks) AFTER the checkpoint is written
  if [ -z "$CK" ] && [ ! -f $FS/polar_ckpt_$T/.done ]; then
    python run_polar.py --model_path "$M" --data_root $FS/polar_data --save_dir $FS/polar_ckpt_$T \
      --num_epochs 10 --batch_size 128 --learning_rate 5e-4 --seed 42 \
      --max_paths_per_sample 50 --target_diff 1 > $FS/polar_train_$T.log 2>&1 \
      && touch $FS/polar_ckpt_$T/.done && log "$T polar trained" \
      || log "$T polar TRAIN FAILED: $(tail -1 $FS/polar_train_$T.log | head -c 120)"
  fi
  CK=$(find $FS/polar_ckpt_$T -name "*.pt" 2>/dev/null | head -1)
  if [ -n "$CK" ] && [ "$(cat $FS/polararm_$T/results.shard*.jsonl 2>/dev/null | wc -l)" -lt 4900 ]; then
    mkdir -p $FS/polararm_$T
    local SA; SA=$(sysarg); local IFSOLD=$IFS; IFS='|'
    python scripts/baselines/polar_eval_mmlu.py --model_path "$M" --checkpoint_path "$CK" \
      --scaffold $SC ${SA:+$SA} --out_dir $FS/polararm_$T --problems data/mmlu_test.jsonl \
      > $FS/polararm_$T/run.log 2>&1; IFS=$IFSOLD
    log "$T polar arm: $(cat $FS/polararm_$T/results.shard*.jsonl 2>/dev/null | wc -l) rows"
  fi
  # --- Dr.LLM features + router + arm
  if [ ! -f $FS/drllm_$T/router/routers.pt ]; then
    python scripts/baselines/drllm/features.py --model_path "$M" \
      --labels $FS/drllm_$T/labels.mmlu_fewshot.$T.jsonl --out_dir $FS/drllm_$T/feat \
      > $FS/drllm_$T/feat.log 2>&1 \
    && python scripts/baselines/drllm/train_router.py --features $(ls $FS/drllm_$T/feat/features.*.pt | head -1) \
      --out_dir $FS/drllm_$T/router > $FS/drllm_$T/train.log 2>&1 \
      && log "$T drllm router trained" || log "$T drllm TRAIN FAILED"
  fi
  if [ -f $FS/drllm_$T/router/routers.pt ] && [ "$(cat $FS/drllmarm_$T/results.shard*.jsonl 2>/dev/null | wc -l)" -lt 980 ]; then
    mkdir -p $FS/drllmarm_$T
    local SA; SA=$(sysarg); local IFSOLD=$IFS; IFS='|'
    python scripts/baselines/drllm/eval_mmlu.py --model_path "$M" \
      --routers $FS/drllm_$T/router/routers.pt --problems data/mmlu_test.jsonl \
      --out_dir $FS/drllmarm_$T --scaffold $SC ${SA:+$SA} --pred_confidence \
      --num_shards 1 --shard_id 0 > $FS/drllmarm_$T/run.log 2>&1; IFS=$IFSOLD
    log "$T drllm arm: $(cat $FS/drllmarm_$T/results.shard*.jsonl 2>/dev/null | wc -l) rows"
  fi
  # --- MindSkip sweep + arm (calibration file is shared, built by the launcher)
  local BEST=""
  for L in 0.001 0.01 0.1; do
    if [ ! -f $FS/msk_${T}_l$L/routers.pt ]; then
      mkdir -p $FS/msk_${T}_l$L
      python scripts/baselines/train_mindskip.py --model_path "$M" --data $FS/msk_calib.jsonl \
        --lambda $L --epochs 10 --val_samples 50 --out $FS/msk_${T}_l$L \
        > $FS/msk_${T}_l$L/train.log 2>&1 || log "$T msk l$L TRAIN FAILED"
    fi
  done
  BEST=$(python - <<PY
import json, glob
best=None
for f in glob.glob("$FS/msk_${T}_l*/val_report.json"):
    r=json.load(open(f)); cap=r["realized_capacity"]; ce=r["val_ce"]
    okb = 0.4 <= cap <= 0.6
    key=(0 if okb else abs(cap-0.5), ce)
    if best is None or key < best[0]: best=(key, f.rsplit("/",1)[0])
print(best[1] if best else "")
PY
)
  if [ -n "$BEST" ] && [ "$(cat $FS/mskarm_$T/results.shard*.jsonl 2>/dev/null | wc -l)" -lt 980 ]; then
    mkdir -p $FS/mskarm_$T
    local SA; SA=$(sysarg); local IFSOLD=$IFS; IFS='|'
    python scripts/baselines/eval_mindskip.py --model_path "$M" --routers $BEST/routers.pt \
      --out_dir $FS/mskarm_$T --scaffold $SC ${SA:+$SA} --exact_match --pred_confidence $SAMP \
      --num_shards 1 --shard_id 0 > $FS/mskarm_$T/run.log 2>&1; IFS=$IFSOLD
    log "$T msk arm ($(basename $BEST)): $(cat $FS/mskarm_$T/results.shard*.jsonl 2>/dev/null | wc -l) rows"
  fi
  log "$T PIPELINE_DONE"
}

# shared calibration file
[ -s $FS/msk_calib.jsonl ] || python scripts/baselines/fewshot/mindskip_fs_data.py \
  --fit_file data/mmlu_fit.jsonl --out $FS/msk_calib.jsonl >> $S 2>&1
log "calibration: $(wc -l < $FS/msk_calib.jsonl) rows"

Q=$FS/queue.txt; LK=$Q.lock
[ -s $Q ] || printf "%s\n" gm31 gm26 lm8 min3 q35 q3 ds > $Q
worker(){
  while :; do
    T=$(flock $LK -c "head -1 $Q 2>/dev/null; sed -i '1d' $Q 2>/dev/null")
    [ -z "$T" ] && break
    grep -q "^${T} PIPELINE_DONE" <(awk '{print $3, $4}' $S 2>/dev/null) && continue
    log "$T -> GPU $CUDA_VISIBLE_DEVICES"
    pipeline $T
  done
}
for g in 0 1 2 3 4; do ( export CUDA_VISIBLE_DEVICES=$g; worker ) & done
wait
log "FEWSHOT_ALL_DONE"
