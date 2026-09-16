#!/bin/bash
# Olmo-3-7B fitting-trajectory ladder on MMLU (hypothesis: less-fitted => more routing work).
# 7 rungs: 4 pretraining checkpoints (raw scaffold) + SFT + DPO + RLVR (chat template).
# Per rung: gates (direct 980 + idev 490) -> [floor] -> search 49x300 -> ev matrix + cand arms.
# No CoT arm (base checkpoints cannot CoT; comparison is routing vs direct few-shot).
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
O=$R/out; S=$O/olmo_status.txt
GPUS=(1 2 3 4 5 6 7); NW=7
SAMP="--temperature 0.6 --top_p 0.95"
log(){ echo "$(date +%m%d-%H:%M) [olmo] $1" >> $S; }

# tag | repo | revision | scaffold   (execution order: anchors first)
RUNGS="
ol_base|allenai/Olmo-3-1025-7B|main|raw
ol_rlvr|allenai/Olmo-3-7B-Instruct|main|plain
ol_sft|allenai/Olmo-3-7B-Instruct-SFT|main|plain
ol_dpo|allenai/Olmo-3-7B-Instruct-DPO|main|plain
ol_s1c|allenai/Olmo-3-1025-7B|stage1-step1413814|raw
ol_s1b|allenai/Olmo-3-1025-7B|stage1-step700000|raw
ol_s1a|allenai/Olmo-3-1025-7B|stage1-step350000|raw
"

fetch(){ # TAG REPO REV -> prints local dir
  local T=$1 REPO=$2 REV=$3 DIR=$R/ckpts/olmo3_$T
  [ -f $DIR/config.json ] && { echo $DIR; return; }
  HF_HUB_OFFLINE=0 python - "$REPO" "$REV" "$DIR" <<PY >/dev/null 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
    allow_patterns=["*.safetensors*","*.json","*.model","*.jinja","tokenizer*","*.txt"])
PY
  echo $DIR
}

run(){ # OUT MODELDIR PROBLEMS ROUTES MAP MNT SCAF EXTRA...
  local OUT=$1 MD=$2 PROB=$3 RT=$4 MAP=$5 MNT=$6 SC=$7; shift 7
  local MAPF=""; [ -n "$MAP" ] && MAPF="--route_map $MAP"
  mkdir -p $O/$OUT
  for w in $(seq 0 $((NW-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[w]} HF_HUB_OFFLINE=1 python compare_programs.py --model_path "$MD" \
      --problems $PROB --out_dir $O/$OUT --routes_file $RT $MAPF \
      --max_new_tokens $MNT --immediate --exact_match --scaffold $SC "$@" \
      --num_shards $NW --shard_id $w > $O/$OUT/s$w.log 2>&1 &
  done
  wait
  log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
}

python - <<PY
import json
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/ol_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range(32))}], open("pool_ol_full.json", "w"))
PY

# ---- phase 1: gates across ALL rungs (the capability curve) ----
echo "$RUNGS" | grep -v '^$' | while IFS='|' read -r T REPO REV SC; do
  MD=$(fetch $T $REPO $REV)
  log "rung $T fetched ($REV, scaffold $SC)"
  run ${T}_direct $MD data/mmlu_test.jsonl pool_ol_full.json "" 120 $SC --pred_confidence $SAMP
  run ${T}_idev   $MD data/mmlu_fit.jsonl  pool_ol_full.json data/ol_idmap.json 16 $SC --gold_evidence
done
log "GATES_ALL_DONE"

# ---- phase 2: search + evidence + cand arms per rung above floor ----
echo "$RUNGS" | grep -v '^$' | while IFS='|' read -r T REPO REV SC; do
  MD=$R/ckpts/olmo3_$T
  ACC=$(python - "$T" <<PY
import json, glob, sys
from collections import defaultdict
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\\"[]").rstrip(".").lower()
per = defaultdict(lambda: [0, 0])
for f in glob.glob("$O/%s_direct/results.shard*.jsonl" % sys.argv[1]):
    for l in open(f):
        r = json.loads(l); s = r["id"].split("-test")[0]
        per[s][1] += 1
        per[s][0] += bool(r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt"))))
print(f"{sum(v[0]/v[1] for v in per.values())/len(per):.4f}" if per else "0")
PY
)
  log "rung $T direct macro = $ACC"
  if python -c "exit(0 if float('$ACC') >= 0.05 else 1)"; then
    mkdir -p $O/${T}_mcts
    worker(){ local i=0
      for t in $(python -c "
import json
print(' '.join(sorted({json.loads(l)['pid'] for l in open('data/mmlu_fit.jsonl')})))"); do
        i=$((i+1)); [ $((i % NW)) -ne $1 ] && continue
        [ -s $O/${T}_mcts/$t.json ] && continue
        CUDA_VISIBLE_DEVICES=${GPUS[$1]} HF_HUB_OFFLINE=1 python bbm_mcts.py --task $t \
          --fit_file data/mmlu_fit.jsonl --model_path "$MD" --scaffold $SC \
          --rollouts 300 --seed 13 --out $O/${T}_mcts/$t.json >> $O/${T}_mcts/run.log 2>&1 \
          || log "mcts $T/$t FAILED"
      done
    }
    for w in $(seq 0 $((NW-1))); do worker $w & done
    wait
    log "rung $T SEARCH_DONE ($(ls $O/${T}_mcts/*.json 2>/dev/null | wc -l)/49)"
    python - "$T" <<PY || { log "rung $T map build FAILED"; continue; }
import json, glob, os, sys, tempfile
T = sys.argv[1]
routes, maps = [], {k: {} for k in range(10)}
for f in sorted(glob.glob(os.path.expanduser("$O/%s_mcts/*.json" % T))):
    j = json.load(open(f)); t = j["task"]
    for k, c in enumerate(j["top"][:10]):
        rid = f"S_{t}_k{k}"
        routes.append({"id": rid, "type": "mcts", "path": c["path"], "reward": c["reward"],
                       "p_gold_items": c.get("p_gold_items")})
        maps[k][t] = rid
def atomic(obj, dst):
    fd, tmp = tempfile.mkstemp(dir="data"); os.close(fd)
    json.dump(obj, open(tmp, "w")); os.replace(tmp, dst)
atomic(routes, f"data/{T}_cand_routes.json")
for k, m in maps.items():
    atomic(m, f"data/{T}_k{k}map.json")
PY
    for k in 0 1 2 3 4 5 6 7 8 9; do
      run ${T}_ev_k$k   $MD data/mmlu_fit.jsonl  data/${T}_cand_routes.json data/${T}_k${k}map.json 16 $SC --gold_evidence
      run ${T}_cand_k$k $MD data/mmlu_test.jsonl data/${T}_cand_routes.json data/${T}_k${k}map.json 120 $SC --pred_confidence $SAMP
    done
    log "rung $T CANDS_DONE"
  else
    log "rung $T BELOW FLOOR (.05) -- search skipped"
  fi
done
log "LADDER_DONE"
