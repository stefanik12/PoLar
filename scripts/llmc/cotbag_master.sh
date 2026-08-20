#!/bin/bash
# CoT+PP with the 15-member bagged design, 20 tasks. Fully detached, resumable.
# Stages: (1) immediate-regime bagged searches for the 10 new tasks
#         (2) winners pool + config index (all 20 tasks, 300 configs)
#         (3) CoT-regime evidence: every member on its task's 10 demo items
#         (4) CoT-2048 test decodes: 15 members x 842 queries
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
export HF_HOME=/data/llmc-michal/hf_cache TMPDIR=/data/llmc-michal/tmp PYTHONPATH=/data/llmc-michal/PoLar
O=/data/llmc-michal/out
log() { echo "$(date +%m%d-%H:%M) $*"; }

log "stage1: searches"
i=0
while IFS=$'\t' read -r t c ids; do
    out="$O/bbm_bag/mcts_${t}_${c}.json"
    [ -s "$out" ] && continue
    while [ "$(jobs -r | wc -l)" -ge 12 ]; do sleep 10; done
    CUDA_VISIBLE_DEVICES=$(( (i+2) % 8 )) python bbm_mcts.py --task "$t" --rollouts 150 \
        --fit_file data/bb_multi_k10_fit.jsonl --item_ids "$ids" --seed $((500 + i)) \
        --out "$out" > "$O/bbm_bag/${t}_${c}.log" 2>&1 &
    i=$((i+1)); sleep 4
done < data/bag_runs3.tsv
wait
n=$(ls $O/bbm_bag/mcts_*.json 2>/dev/null | wc -l)
log "stage1 done: $n/300 winner files"
for retry in 1 2; do
    [ "$n" -ge 300 ] && break
    i=0
    while IFS=$'\t' read -r t c ids; do
        out="$O/bbm_bag/mcts_${t}_${c}.json"
        [ -s "$out" ] && continue
        while [ "$(jobs -r | wc -l)" -ge 6 ]; do sleep 10; done
        CUDA_VISIBLE_DEVICES=$(( (i+5) % 8 )) python bbm_mcts.py --task "$t" --rollouts 150 \
            --fit_file data/bb_multi_k10_fit.jsonl --item_ids "$ids" --seed $((900 + i)) \
            --out "$out" > "$O/bbm_bag/${t}_${c}.retry.log" 2>&1 &
        i=$((i+1)); sleep 6
    done < data/bag_runs3.tsv
    wait
    n=$(ls $O/bbm_bag/mcts_*.json 2>/dev/null | wc -l)
    log "stage1 retry$retry: $n/300"
done

log "stage2: pool + maps"
python3 bag_oob.py --stage pool
python3 cotbag_maps.py
python3 -c "
import json
tasks = set(open(\"data/cotbag_tasks.txt\").read().split())
rows = [l for l in open(\"data/bb_multi_k10_fit.jsonl\") if json.loads(l)[\"pid\"] in tasks]
open(\"data/cotbag_fit_items.jsonl\",\"w\").writelines(rows)
print(\"fit items:\", len(rows))"

log "stage3: CoT evidence for member weighting (15 passes x 200 items)"
for r in $(seq 0 14); do
    PROBLEMS=data/cotbag_fit_items.jsonl OUT_DIR=$O/cotbag_ev ROUTES_FILE=pool_bag.json \
    MAX_NEW_TOKENS=2048 NUM_SHARDS=12 STAGGER=4 \
    EXTRA_ARGS="--cot_gold_evidence --route_map data/cotbag_rank$r.json" IMMEDIATE=0 \
    bash llmc_run.sh
    log "stage3 pass $r done: $(cat $O/cotbag_ev/results.shard*.jsonl 2>/dev/null | wc -l) records"
done

log "stage4: CoT test decodes (15 passes x 842 queries)"
for r in $(seq 0 14); do
    PROBLEMS=data/bb_ext50_cotbag.jsonl OUT_DIR=$O/cotbag_test ROUTES_FILE=pool_bag.json \
    MAX_NEW_TOKENS=2048 NUM_SHARDS=12 STAGGER=4 \
    EXTRA_ARGS="--exact_match --route_map data/cotbag_rank$r.json" IMMEDIATE=0 \
    bash llmc_run.sh
    log "stage4 pass $r done: $(cat $O/cotbag_test/results.shard*.jsonl 2>/dev/null | wc -l) records"
done
log "COTBAG_ALL_DONE"
