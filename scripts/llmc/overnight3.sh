#!/bin/bash
# Overnight v3: two concurrent 16-shard streams, 4 procs/GPU, no idle halves.
#  Stream A (out: cotbag_ev, cotbag_test): S1 remainder -> vanilla-CoT test -> CoT ranks 0-7
#  Stream B (out: cotbag_test_imm, cotbag_test_b): immediate members+full -> CoT ranks 8-14
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
log() { echo "$(date +%m%d-%H:%M) $*"; }
run() { # problems outdir mnt imm extra
    PROBLEMS=$1 OUT_DIR=$2 ROUTES_FILE=pool_bag.json MAX_NEW_TOKENS=$3 NUM_SHARDS=16 STAGGER=4 \
    EXTRA_ARGS="$5" IMMEDIATE=$4 bash llmc_run.sh
}
{
log "A: S1 remainder"
run data/cotbag_fit_items.jsonl $O/cotbag_ev 2048 0 "--cot_gold_evidence --route_map data/map_full.json"
log "A: vanilla CoT test"
run data/bb_ext50_cotbag.jsonl $O/cotbag_test 2048 0 "--exact_match --pred_confidence --route_map data/map_full.json"
for r in 0 1 2 3 4 5 6 7; do
    run data/bb_ext50_cotbag.jsonl $O/cotbag_test 2048 0 "--exact_match --pred_confidence --route_map data/cotbag_rank$r.json"
    log "A: CoT rank $r done ($(cat $O/cotbag_test/results.shard*.jsonl 2>/dev/null | wc -l))"
done
log "A_DONE"
} >> $O/overnight3_a.txt 2>&1 &
{
log "B: immediate members+full"
for m in data/map_full.json data/cotbag_rank{0..14}.json; do
    run data/bb_ext50_cotbag.jsonl $O/cotbag_test_imm 80 1 "--exact_match --pred_confidence --route_map $m"
done
log "B: immediate done ($(cat $O/cotbag_test_imm/results.shard*.jsonl 2>/dev/null | wc -l))"
for r in 8 9 10 11 12 13 14; do
    run data/bb_ext50_cotbag.jsonl $O/cotbag_test_b 2048 0 "--exact_match --pred_confidence --route_map data/cotbag_rank$r.json"
    log "B: CoT rank $r done ($(cat $O/cotbag_test_b/results.shard*.jsonl 2>/dev/null | wc -l))"
done
log "B_DONE"
} >> $O/overnight3_b.txt 2>&1 &
wait
log "OVERNIGHT3_ALL_DONE" >> $O/overnight3_a.txt
