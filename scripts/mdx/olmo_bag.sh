#!/bin/bash
# EXACT reproduction of the DS-era bagged route-voting pipeline (vote5/vote15/softVote15)
# on the Olmo-3 fitting ladder. Per rung x subject: 15 member searches (member r fits on
# the 8 demos excluding held pair PAIRS[r], seed 13+r, 300 rollouts), member top-1 routes
# (mk_mcts_routes semantics), 15 member test arms (card sampling + pred_confidence),
# 15 member OOB evidence passes (gold_evidence on all fit items; held-pair mean = weight).
# Runs AFTER the ladder (waits for LADDER_DONE). Rung order: fitting-axis ends first.
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
O=$R/out; S=$O/olmo_bag_status.txt
GPUS=(1 2 3 4 5 6 7); NW=7
SAMP="--temperature 0.6 --top_p 0.95"
log(){ echo "$(date +%m%d-%H:%M) [olbag] $1" >> $S; }

RUNGS="
ol_s1a|raw
ol_base|raw
ol_rlvr|plain
ol_s1b|raw
ol_s1c|raw
ol_sft|plain
ol_dpo|plain
"
until grep -q "LADDER_DONE" $O/olmo_status.txt 2>/dev/null; do sleep 600; done
log "ladder finished; bagged reproduction starts"

SUBJ=$(python -c "
import json
print(' '.join(sorted({json.loads(l)['pid'] for l in open('data/mmlu_fit.jsonl')})))")

echo "$RUNGS" | grep -v '^$' | while IFS='|' read -r T SC; do
  MD=$R/ckpts/olmo3_$T
  # 1) 15 member searches per subject (EXACT: PAIRS table, item_ids on 8 in-bag, seed 13+r)
  worker(){ local i=0
    for t in $SUBJ; do for r in $(seq 0 14); do
      i=$((i+1)); [ $((i % NW)) -ne $1 ] && continue
      o=$O/bag_${T}_m$r; mkdir -p $o
      [ -s $o/$t.json ] && continue
      keep=$(python -c "
PAIRS=[(0,1),(2,3),(4,5),(6,7),(8,9),(0,2),(1,4),(3,6),(5,8),(7,9),(0,3),(1,5),(2,7),(4,9),(6,8)]
held=PAIRS[$r]
print(','.join(f'${t}-fit{i}-ord0' for i in range(10) if i not in held))")
      CUDA_VISIBLE_DEVICES=${GPUS[$1]} python bbm_mcts.py --task $t --fit_file data/mmlu_fit.jsonl \
        --model_path $MD --scaffold $SC --rollouts 300 --seed $((13 + r)) \
        --item_ids "$keep" --out $o/$t.json >> $o/run.log 2>&1 \
        || log "bag_${T}_m$r $t FAILED"
    done; done
  }
  for w in $(seq 0 $((NW-1))); do worker $w & done
  wait
  n=$(ls $O/bag_${T}_m*/*.json 2>/dev/null | wc -l)
  [ "$n" -eq 735 ] || { log "rung $T ABORT: $n/735 member searches (rerun resumes)"; continue; }
  log "rung $T member searches done (735/735)"
  # 2) member routes+maps (mk_mcts_routes semantics: top-1 per subject)
  for m in $(seq 0 14); do
    python - $O/bag_${T}_m$m data/bag_${T}_m$m <<'PY' >> $S 2>&1
import json, glob, sys
d, pref = sys.argv[1:3]
routes, rmap = [], {}
for f in sorted(glob.glob(f"{d}/*.json")):
    j = json.load(open(f)); t = j["task"]; best = j["top"][0]
    routes.append({"id": f"S_{t}", "type": "mcts", "path": best["path"],
                   "reward": best["reward"], "full_reward": j["full_reward"]})
    rmap[t] = f"S_{t}"
assert len(routes) == 49, f"{pref}: only {len(routes)} subjects"
json.dump(routes, open(f"{pref}_routes.json", "w"))
json.dump(rmap, open(f"{pref}_map.json", "w"))
print(f"{pref}: {len(routes)} subjects")
PY
  done
  # 3) 15 member test arms + 4) 15 OOB evidence passes
  run(){ # OUT PROB MAPPREF MNT EXTRA...
    local OUT=$1 PROB=$2 MP=$3 MNT=$4; shift 4
    mkdir -p $O/$OUT
    for w in $(seq 0 $((NW-1))); do
      CUDA_VISIBLE_DEVICES=${GPUS[w]} python compare_programs.py --model_path $MD \
        --problems $PROB --out_dir $O/$OUT --routes_file data/${MP}_routes.json \
        --route_map data/${MP}_map.json --max_new_tokens $MNT --immediate --exact_match \
        --scaffold $SC "$@" --num_shards $NW --shard_id $w > $O/$OUT/s$w.log 2>&1 &
    done
    wait
    log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
  }
  for m in $(seq 0 14); do
    run bagarm_${T}_m$m data/mmlu_test.jsonl bag_${T}_m$m 120 --pred_confidence $SAMP
    run oobev_${T}_m$m  data/mmlu_fit.jsonl  bag_${T}_m$m 16  --gold_evidence
  done
  log "rung $T BAG_DONE"
done
log "BAG_ALL_DONE"
