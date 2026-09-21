#!/bin/bash
# Generalized fitting-trajectory ladder (Olmo-ladder configuration, parameterized).
# Env: FAM (family tag), RUNGS (tag|repo|revision|scaffold lines), GPUS (space list),
#      DEPTH, STATUSF. Config matched to olmo_ladder.sh: card sampling 0.6/0.95,
#      direct 120tok immediate + pred_confidence; idev/ev 16tok gold_evidence;
#      bbm_mcts 300 rollouts seed 13; floor 0.05; cand arms k0-9 120tok + pred_confidence.
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
O=$R/out; S=$O/$STATUSF
read -ra GPUSET <<< "$GPUS"; NW=${#GPUSET[@]}
SAMP="--temperature 0.6 --top_p 0.95"
log(){ echo "$(date +%m%d-%H:%M) [$FAM] $1" >> $S; }

fetch(){ local T=$1 REPO=$2 REV=$3 DIR=$R/ckpts/${FAM}_$T
  [ -f $DIR/config.json ] && { echo $DIR; return; }
  HF_HUB_OFFLINE=0 python - "$REPO" "$REV" "$DIR" <<PY >/dev/null 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
    allow_patterns=["*.safetensors*","*.json","*.model","*.jinja","tokenizer*","*.txt"])
PY
  [ -f $DIR/config.json ] || log "FETCH FAILED for $T ($REPO@$REV)"
  echo $DIR
}
run(){ local OUT=$1 MD=$2 PROB=$3 RT=$4 MAP=$5 MNT=$6 SC=$7; shift 7
  local MAPF=""; [ -n "$MAP" ] && MAPF="--route_map $MAP"
  mkdir -p $O/$OUT
  for w in $(seq 0 $((NW-1))); do
    CUDA_VISIBLE_DEVICES=${GPUSET[w]} HF_HUB_OFFLINE=1 python compare_programs.py --model_path "$MD" \
      --problems $PROB --out_dir $O/$OUT --routes_file $RT $MAPF \
      --max_new_tokens $MNT --immediate --exact_match --scaffold $SC "$@" \
      --num_shards $NW --shard_id $w > $O/$OUT/s$w.log 2>&1 < /dev/null &
  done
  wait
  log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
}
python - <<PY
import json
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/${FAM}_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range($DEPTH))}], open("pool_${FAM}_full.json", "w"))
PY
# phase 1: gates for all rungs (capability curve first)
echo "$RUNGS" | grep -v '^$' | while IFS='|' read -r T REPO REV SC; do
  MD=$(fetch $T $REPO $REV)
  log "rung $T fetched ($REV, $SC)"
  run ${FAM}_${T}_direct $MD data/mmlu_test.jsonl pool_${FAM}_full.json "" 120 $SC --pred_confidence $SAMP
  NR=$(cat $O/${FAM}_${T}_direct/results.shard*.jsonl 2>/dev/null | wc -l)
  [ "$NR" -eq 0 ] && { log "FATAL: 0 rows on $T direct (worker crash, not capability) -- aborting"; tail -3 $O/${FAM}_${T}_direct/s0.log >> $S; exit 1; }
  run ${FAM}_${T}_idev   $MD data/mmlu_fit.jsonl  pool_${FAM}_full.json data/${FAM}_idmap.json 16 $SC --gold_evidence
done
log "GATES_ALL_DONE"
# phase 2: search + ev matrix + cand arms per rung above floor
SUBJ=$(python -c "
import json
print(' '.join(sorted({json.loads(l)['pid'] for l in open('data/mmlu_fit.jsonl')})))")
echo "$RUNGS" | grep -v '^$' | while IFS='|' read -r T REPO REV SC; do
  MD=$R/ckpts/${FAM}_$T
  ACC=$(python - "$O/${FAM}_${T}_direct" <<'PY'
import json, glob, sys
from collections import defaultdict
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
per = defaultdict(lambda: [0, 0])
for f in glob.glob(sys.argv[1] + "/results.shard*.jsonl"):
    for l in open(f):
        r = json.loads(l); s = r["id"].split("-test")[0]
        per[s][1] += 1
        per[s][0] += bool(r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt"))))
print(f"{sum(v[0]/v[1] for v in per.values())/len(per):.4f}" if per else "0")
PY
)
  log "rung $T direct macro = $ACC"
  python -c "exit(0 if float('$ACC') >= 0.05 else 1)" || { log "rung $T BELOW FLOOR -- skipped"; continue; }
  mkdir -p $O/${FAM}_${T}_mcts
  worker(){ local i=0
    for t in $SUBJ; do
      i=$((i+1)); [ $((i % NW)) -ne $1 ] && continue
      [ -s $O/${FAM}_${T}_mcts/$t.json ] && continue
      CUDA_VISIBLE_DEVICES=${GPUSET[$1]} HF_HUB_OFFLINE=1 python bbm_mcts.py --task $t \
        --fit_file data/mmlu_fit.jsonl --model_path "$MD" --scaffold $SC \
        --rollouts 300 --seed 13 --out $O/${FAM}_${T}_mcts/$t.json >> $O/${FAM}_${T}_mcts/run.log 2>&1 < /dev/null \
        || log "mcts $T/$t FAILED"
    done
  }
  for w in $(seq 0 $((NW-1))); do worker $w & done
  wait
  NJ=$(ls $O/${FAM}_${T}_mcts/*.json 2>/dev/null | wc -l)
  log "rung $T SEARCH_DONE ($NJ/49)"
  [ "$NJ" -lt 49 ] && { log "rung $T search incomplete -- cands skipped"; continue; }
  python - "$O/${FAM}_${T}_mcts" "data/${FAM}_${T}" <<'PY' || { log "rung $T map build FAILED"; continue; }
import json, glob, os, sys, tempfile
md, pref = sys.argv[1:3]
routes, maps = [], {k: {} for k in range(10)}
for f in sorted(glob.glob(md + "/*.json")):
    j = json.load(open(f)); t = j["task"]
    for k, c in enumerate(j["top"][:10]):
        rid = f"S_{t}_k{k}"
        routes.append({"id": rid, "type": "mcts", "path": c["path"], "reward": c["reward"],
                       "p_gold_items": c.get("p_gold_items")})
        maps[k][t] = rid
assert len({r["id"].split("_k")[0] for r in routes}) == 49
def atomic(obj, dst):
    fd, tmp = tempfile.mkstemp(dir="data"); os.close(fd)
    json.dump(obj, open(tmp, "w")); os.replace(tmp, dst)
atomic(routes, f"{pref}_cand_routes.json")
for k, m in maps.items():
    atomic(m, f"{pref}_k{k}map.json")
PY
  for k in 0 1 2 3 4 5 6 7 8 9; do
    run ${FAM}_${T}_ev_k$k   $MD data/mmlu_fit.jsonl  data/${FAM}_${T}_cand_routes.json data/${FAM}_${T}_k${k}map.json 16 $SC --gold_evidence
    run ${FAM}_${T}_cand_k$k $MD data/mmlu_test.jsonl data/${FAM}_${T}_cand_routes.json data/${FAM}_${T}_k${k}map.json 120 $SC --pred_confidence $SAMP
  done
  log "rung $T CANDS_DONE"
done
log "TRAJ_DONE"
