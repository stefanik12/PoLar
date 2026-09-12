#!/bin/bash
# Gemma-4-31B-it MMLU confSwitch pipeline (port of min3_pipeline.sh).
# PHASE=gates|search|cot|cands ; NODE=0|1 (two-node shard split, gates = node 0 only).
# 31B does not fit one A100 -> workers are GPU PAIRS with POLAR_DEVICE_MAP=auto.
source $HOME/polar-venvs/tf5mdx/bin/activate
export HF_HOME=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$HOME/tmp PYTHONPATH=$HOME/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/PoLar
M="google/gemma-4-31B-it"
SAMP="--temperature 1.0 --top_p 0.95 --top_k 64"   # Gemma-4 model-card sampling
NODE=${NODE:-0}
GPW=${GPW:-2}            # GPUs per worker (31B does not fit one A100-40G)
WPN=$((8/GPW))           # workers per node
DMAP=${DMAP:-balanced}   # even split leaves headroom on every card
O=$HOME/polar_out
S=$O/gm31_status.txt
log(){ echo "$(date +%m%d-%H:%M) [gm31 n$NODE] $1" >> $S; }

run(){ # OUTDIR PROBLEMS ROUTES MAP MNT IMM EXTRA...  (NSH/SHOFF set by caller)
  local OUT=$1 PROB=$2 RT=$3 MAP=$4 MNT=$5 IMM=$6; shift 6
  local IMMF=""; [ "$IMM" = 1 ] && IMMF="--immediate"
  local MAPF=""; [ -n "$MAP" ] && MAPF="--route_map $MAP"
  mkdir -p $O/$OUT
  for w in $(seq 0 $((WPN-1))); do
    CUDA_VISIBLE_DEVICES=$(seq -s, $((GPW*w)) $((GPW*w+GPW-1))) POLAR_DEVICE_MAP=$DMAP \
    python compare_programs.py --model_path "$M" \
      --problems $PROB --out_dir $O/$OUT --routes_file $RT $MAPF \
      --max_new_tokens $MNT $IMMF --exact_match --scaffold gemma4 "$@" \
      --num_shards $NSH --shard_id $((SHOFF+w)) > $O/$OUT/s$((SHOFF+w)).log 2>&1 &
  done
  wait
  log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows total"
}

case "$PHASE" in
gates)  # node 0 only: identity direct arm + identity evidence, then hard sanity gate
  python - <<PY
import json
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/gm31_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range(60))}], open("pool_gm31_full.json", "w"))
print("identity pool/map written:", len(subs), "subjects")
PY
  NSH=$WPN SHOFF=0 run gm31_mmlu_direct data/mmlu_test.jsonl pool_gm31_full.json "" 120 1 --pred_confidence $SAMP
  NSH=$WPN SHOFF=0 run gm31_mmlu_idev  data/mmlu_fit.jsonl  pool_gm31_full.json data/gm31_idmap.json 16 1 --gold_evidence
  python scripts/mdx/gm31_gate_eval.py > $O/gm31_gate.txt 2>&1
  GATE=$?
  cat $O/gm31_gate.txt >> $S
  if [ $GATE -ne 0 ]; then log "GATE_FAILED -- halting chain"; exit 1; fi
  log "GATES_DONE"
  ;;
search) # 49 subjects x bbm_mcts 300 rollouts, split across 2 nodes x 4 pair-workers
  [ "$(cat $O/gm31_mmlu_direct/results.shard*.jsonl 2>/dev/null | wc -l)" -lt 900 ] && { log "search ABORT: direct arm incomplete"; exit 1; }
  SUBJ=$(python -c "
import json
print(' '.join(sorted({json.loads(l)['pid'] for l in open('data/mmlu_fit.jsonl')})))")
  mkdir -p $O/gm31_mcts
  worker(){ local i=0
    for t in $SUBJ; do
      i=$((i+1)); [ $((i % (2*WPN) )) -ne $(( NODE*WPN + $1 )) ] && continue
      [ -s $O/gm31_mcts/$t.json ] && continue
      CUDA_VISIBLE_DEVICES=$(seq -s, $((GPW*$1)) $((GPW*$1+GPW-1))) POLAR_DEVICE_MAP=$DMAP \
      python bbm_mcts.py --task $t --fit_file data/mmlu_fit.jsonl \
        --model_path "$M" --scaffold gemma4 --rollouts 300 --seed 13 \
        --out $O/gm31_mcts/$t.json >> $O/gm31_mcts/run_n$NODE.log 2>&1 \
        && log "mcts $t done" || log "mcts $t FAILED"
    done
  }
  for w in $(seq 0 $((WPN-1))); do worker $w & done
  wait
  log "SEARCH_NODE_DONE ($(ls $O/gm31_mcts/*.json 2>/dev/null | wc -l)/49 subjects total)"
  ;;
cot)   # vanilla CoT, 10k cap, card sampling, thinking on (compare_programs gemma4 CoT scaffold)
  NSH=$((2*WPN)) SHOFF=$((NODE*WPN)) run gm31_mmlu_cot10k data/mmlu_test.jsonl pool_gm31_full.json "" 10000 0 --pred_confidence $SAMP
  log "COT_NODE_DONE"
  ;;
cands) # top-10 searched candidates: full few-shot probability matrix + test arms
  NJ=$(ls $O/gm31_mcts/*.json 2>/dev/null | wc -l)
  [ "$NJ" -lt 49 ] && { log "cands ABORT: only $NJ/49 mcts jsons"; exit 1; }
  NEWEST=$(ls -t $O/gm31_mcts/*.json | head -1)
  if [ "$NODE" = 0 ]; then
    if [ -s data/gm31_maps_done ] && [ data/gm31_maps_done -nt "$NEWEST" ]; then
      log "cands maps up-to-date, rebuild skipped"
    else
      rm -f data/gm31_maps_done
      python - <<PY || { log "cands ABORT: map build FAILED"; exit 1; }
import json, glob, os, tempfile
routes, maps = [], {k: {} for k in range(10)}
for f in sorted(glob.glob(os.path.expanduser("~/polar_out/gm31_mcts/*.json"))):
    j = json.load(open(f)); t = j["task"]
    for k, c in enumerate(j["top"][:10]):
        rid = f"S_{t}_k{k}"
        routes.append({"id": rid, "type": "mcts", "path": c["path"], "reward": c["reward"],
                       "p_gold_items": c.get("p_gold_items")})
        maps[k][t] = rid
def atomic(obj, dst):
    fd, tmp = tempfile.mkstemp(dir="data"); os.close(fd)
    json.dump(obj, open(tmp, "w")); os.replace(tmp, dst)
atomic(routes, "data/gm31_cand_routes.json")
for k, m in maps.items():
    atomic(m, f"data/gm31_k{k}map.json")
print("cand routes", len(routes))
PY
      echo ok > data/gm31_maps_done
      log "cands maps rebuilt"
    fi
  else
    # wait until node 0's maps are FRESH (newer than the newest mcts json) --
    # a stale sentinel from a previous cands attempt must not release the barrier
    for i in $(seq 1 2160); do
      [ -s data/gm31_maps_done ] && [ data/gm31_maps_done -nt "$NEWEST" ] && break
      sleep 20
    done
    { [ -s data/gm31_maps_done ] && [ data/gm31_maps_done -nt "$NEWEST" ]; } \
      || { log "cands ABORT n1: fresh maps never appeared (12h)"; exit 1; }
  fi
  # few-shot probability matrix: ALL candidates x ALL 490 LOO demo items (offline re-analysis)
  for k in 0 1 2 3 4 5 6 7 8 9; do
    NSH=$((2*WPN)) SHOFF=$((NODE*WPN)) run gm31_ev_k$k data/mmlu_fit.jsonl data/gm31_cand_routes.json data/gm31_k${k}map.json 16 1 --gold_evidence
  done
  log "EVIDENCE_MATRIX_NODE_DONE"
  for k in 0 1 2 3 4 5 6 7 8 9; do
    NSH=$((2*WPN)) SHOFF=$((NODE*WPN)) run gm31_cand_k$k data/mmlu_test.jsonl data/gm31_cand_routes.json data/gm31_k${k}map.json 120 1 --pred_confidence $SAMP
  done
  log "CANDS_NODE_DONE"
  ;;
esac
