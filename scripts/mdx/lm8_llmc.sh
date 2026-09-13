#!/bin/bash
# Gemma-4-31B-it MMLU confSwitch pipeline on llmc-gpu-2.
# Single host, GPUs 1-7 (GPU 0 belongs to another user's job -- do not touch).
# 96GB Blackwell => one GPU per worker, no device_map sharding.
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
command -v python >/dev/null || { echo "venv python missing -- aborting" >> $R/out/lm8_status.txt; exit 1; }
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
M="meta-llama/Llama-3.1-8B-Instruct"
SAMP="--temperature 0.6 --top_p 0.9"
# scaffold A/B (Sep 14): bare plain scaffold scored .377 strict / .647 loose (letter
# answers + option paraphrase); this system prompt -> .497/.648. Canonical for lm8.
SYS="Answer with the exact text of the correct answer option, copied verbatim. Never answer with just the option letter and never paraphrase the option."   # Gemma-4 model-card sampling
GPUS=(1 2 3 4 5 6 7); NW=7
O=$R/out
S=$O/lm8_status.txt
export LM8_OUT=$O
log(){ echo "$(date +%m%d-%H:%M) [lm8 llmc] $1" >> $S; }

run(){ # OUTDIR PROBLEMS ROUTES MAP MNT IMM EXTRA...
  local OUT=$1 PROB=$2 RT=$3 MAP=$4 MNT=$5 IMM=$6; shift 6
  local IMMF=""; [ "$IMM" = 1 ] && IMMF="--immediate"
  local MAPF=""; [ -n "$MAP" ] && MAPF="--route_map $MAP"
  mkdir -p $O/$OUT
  for w in $(seq 0 $((NW-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[w]} python compare_programs.py --model_path "$M" \
      --problems $PROB --out_dir $O/$OUT --routes_file $RT $MAPF \
      --max_new_tokens $MNT $IMMF --exact_match --scaffold plain --system_prompt "$SYS" "$@" \
      --num_shards $NW --shard_id $w > $O/$OUT/s$w.log 2>&1 &
  done
  wait
  log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
}

mkdir -p $O
log "driver up; waiting for weights"
until grep -q DOWNLOADL8_DONE $R/logs/dl_l8.log 2>/dev/null; do sleep 30; done
log "weights ready; GPU state: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"

CUDA_VISIBLE_DEVICES=2 python scripts/mdx/lm8_smoke.py > $O/lm8_patchsmoke.log 2>&1 \
  || { log "PATCH SMOKE FAILED"; tail -3 $O/lm8_patchsmoke.log >> $S; exit 1; }
log "patch smoke: $(grep -o 'identity.*' $O/lm8_patchsmoke.log | head -1)"

python - <<PY
import json
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/lm8_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range(32))}], open("pool_lm8_full.json", "w"))
print("identity pool/map:", len(subs), "subjects")
PY

# --- smoke: 4 direct items + 2 evidence items on one GPU, prod flags ---
CUDA_VISIBLE_DEVICES=2 python compare_programs.py --model_path "$M" \
  --problems data/mmlu_test.jsonl --out_dir $O/lm8_smoke_direct \
  --routes_file pool_lm8_full.json --max_new_tokens 120 --immediate --exact_match \
  --scaffold plain --system_prompt "$SYS" --pred_confidence $SAMP --num_shards 1 --shard_id 0 --limit 4 \
  > $O/smoke_direct.log 2>&1
CUDA_VISIBLE_DEVICES=2 python compare_programs.py --model_path "$M" \
  --problems data/mmlu_fit.jsonl --out_dir $O/lm8_smoke_ev \
  --routes_file pool_lm8_full.json --route_map data/lm8_idmap.json \
  --max_new_tokens 16 --immediate --exact_match --scaffold plain --system_prompt "$SYS" --gold_evidence \
  --num_shards 1 --shard_id 0 --limit 2 > $O/smoke_ev.log 2>&1
NS=$(cat $O/lm8_smoke_direct/results.shard0.jsonl 2>/dev/null | wc -l)
NE=$(cat $O/lm8_smoke_ev/results.shard0.jsonl 2>/dev/null | wc -l)
if [ "$NS" -lt 4 ] || [ "$NE" -lt 2 ]; then
  log "SMOKE FAILED (direct $NS/4, ev $NE/2) -- aborting"; tail -5 $O/smoke_direct.log >> $S; exit 1
fi
log "smoke ok (direct $NS/4, ev $NE/2): $(python -c "
import json
rs=[json.loads(l) for l in open('$O/lm8_smoke_direct/results.shard0.jsonl')]
ev=[json.loads(l) for l in open('$O/lm8_smoke_ev/results.shard0.jsonl')]
print('answers', [r.get('answer') for r in rs], 'conf', [r.get('ans_conf') for r in rs], 'p_gold', [round(e.get('p_gold') or -1, 3) for e in ev])")"

# --- gates ---
run lm8_mmlu_direct data/mmlu_test.jsonl pool_lm8_full.json "" 120 1 --pred_confidence $SAMP
run lm8_mmlu_idev  data/mmlu_fit.jsonl  pool_lm8_full.json data/lm8_idmap.json 16 1 --gold_evidence
python scripts/mdx/lm8_gate_eval.py > $O/lm8_gate.txt 2>&1
GATE=$?; cat $O/lm8_gate.txt >> $S
[ $GATE -ne 0 ] && { log "GATE_FAILED -- stopping"; exit 1; }
log "GATES_DONE"

# --- search: 49 subjects x 300 rollouts ---
SUBJ=$(python -c "
import json
print(' '.join(sorted({json.loads(l)['pid'] for l in open('data/mmlu_fit.jsonl')})))")
mkdir -p $O/lm8_mcts
worker(){ local i=0
  for t in $SUBJ; do
    i=$((i+1)); [ $((i % NW)) -ne $1 ] && continue
    [ -s $O/lm8_mcts/$t.json ] && continue
    CUDA_VISIBLE_DEVICES=${GPUS[$1]} python bbm_mcts.py --task $t --fit_file data/mmlu_fit.jsonl \
      --model_path "$M" --scaffold plain --system_prompt "$SYS" --rollouts 300 --seed 13 \
      --out $O/lm8_mcts/$t.json >> $O/lm8_mcts/run.log 2>&1 \
      && log "mcts $t done" || log "mcts $t FAILED"
  done
}
for w in $(seq 0 $((NW-1))); do worker $w & done
wait
NJ=$(ls $O/lm8_mcts/*.json 2>/dev/null | wc -l)
log "SEARCH_DONE ($NJ/49 subjects)"
[ "$NJ" -lt 49 ] && { log "search incomplete -- stopping before cands"; exit 1; }

# --- cot ---
run lm8_mmlu_cot10k data/mmlu_test.jsonl pool_lm8_full.json "" 10000 0 --pred_confidence $SAMP
log "COT_DONE"

# --- cands: few-shot probability matrix + test arms ---
python - <<PY || { log "map build FAILED"; exit 1; }
import json, glob, os, tempfile
routes, maps = [], {k: {} for k in range(10)}
for f in sorted(glob.glob("$O/lm8_mcts/*.json")):
    j = json.load(open(f)); t = j["task"]
    for k, c in enumerate(j["top"][:10]):
        rid = f"S_{t}_k{k}"
        routes.append({"id": rid, "type": "mcts", "path": c["path"], "reward": c["reward"],
                       "p_gold_items": c.get("p_gold_items")})
        maps[k][t] = rid
def atomic(obj, dst):
    fd, tmp = tempfile.mkstemp(dir="data"); os.close(fd)
    json.dump(obj, open(tmp, "w")); os.replace(tmp, dst)
atomic(routes, "data/lm8_cand_routes.json")
for k, m in maps.items():
    atomic(m, f"data/lm8_k{k}map.json")
print("cand routes", len(routes))
PY
for k in 0 1 2 3 4 5 6 7 8 9; do
  run lm8_ev_k$k data/mmlu_fit.jsonl data/lm8_cand_routes.json data/lm8_k${k}map.json 16 1 --gold_evidence
done
log "EVIDENCE_MATRIX_DONE"
for k in 0 1 2 3 4 5 6 7 8 9; do
  run lm8_cand_k$k data/mmlu_test.jsonl data/lm8_cand_routes.json data/lm8_k${k}map.json 120 1 --pred_confidence $SAMP
done
log "CANDS_DONE"

python scripts/mdx/lm8_verdict.py > $O/lm8_verdict.txt 2>&1
cat $O/lm8_verdict.txt >> $S
log "ALL_DONE"
