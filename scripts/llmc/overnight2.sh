#!/bin/bash
# Overnight v2: uniform-confidence prediction logs for fusion strategies.
#  S1 vanilla-CoT demo evidence (switch-policy input)      ~20 min
#  S2 immediate-regime: 15 members + full, w/ confidence   ~2 h
#  S3 vanilla CoT test w/ confidence                       ~1 h
#  S4 CoT-regime: 15 members, w/ confidence                ~8-11 h
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
log() { echo "$(date +%m%d-%H:%M) $*"; }

log "S1: vanilla-CoT demo evidence"
PROBLEMS=data/cotbag_fit_items.jsonl OUT_DIR=$O/cotbag_ev ROUTES_FILE=pool_bag.json \
MAX_NEW_TOKENS=2048 NUM_SHARDS=12 STAGGER=4 \
EXTRA_ARGS="--cot_gold_evidence --route_map data/map_full.json" IMMEDIATE=0 bash llmc_run.sh
log "S1 done: $(cat $O/cotbag_ev/results.shard*.jsonl 2>/dev/null | wc -l) evidence records total"

log "S2: immediate decodes (15 members + full)"
for m in data/map_full.json data/cotbag_rank{0..14}.json; do
    PROBLEMS=data/bb_ext50_cotbag.jsonl OUT_DIR=$O/cotbag_test_imm ROUTES_FILE=pool_bag.json \
    MAX_NEW_TOKENS=80 NUM_SHARDS=12 STAGGER=4 \
    EXTRA_ARGS="--exact_match --pred_confidence --route_map $m" IMMEDIATE=1 bash llmc_run.sh
done
log "S2 done: $(cat $O/cotbag_test_imm/results.shard*.jsonl 2>/dev/null | wc -l) records"

log "S3: vanilla CoT test w/ confidence"
PROBLEMS=data/bb_ext50_cotbag.jsonl OUT_DIR=$O/cotbag_test ROUTES_FILE=pool_bag.json \
MAX_NEW_TOKENS=2048 NUM_SHARDS=12 STAGGER=4 \
EXTRA_ARGS="--exact_match --pred_confidence --route_map data/map_full.json" IMMEDIATE=0 bash llmc_run.sh
log "S3 done"

log "S4: CoT member decodes (15 passes, priority task order)"
for r in $(seq 0 14); do
    PROBLEMS=data/bb_ext50_cotbag.jsonl OUT_DIR=$O/cotbag_test ROUTES_FILE=pool_bag.json \
    MAX_NEW_TOKENS=2048 NUM_SHARDS=12 STAGGER=4 \
    EXTRA_ARGS="--exact_match --pred_confidence --route_map data/cotbag_rank$r.json" IMMEDIATE=0 bash llmc_run.sh
    log "S4 pass $r done: $(cat $O/cotbag_test/results.shard*.jsonl 2>/dev/null | wc -l) records"
done
log "OVERNIGHT2_ALL_DONE"
