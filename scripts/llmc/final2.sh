#!/bin/bash
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
run() { PROBLEMS=data/bb_ext50_cotbag.jsonl OUT_DIR=$1 ROUTES_FILE=pool_bag.json MAX_NEW_TOKENS=2048 \
       NUM_SHARDS=16 STAGGER=4 EXTRA_ARGS="--exact_match --pred_confidence --route_map data/cotbag_rank$2.json" \
       IMMEDIATE=0 bash llmc_run.sh; }
{ run $O/cotbag_test 6; echo "$(date +%m%d-%H:%M) rank6 done"; } >> $O/overnight3_a.txt 2>&1 &
{ run $O/cotbag_test_c 7; echo "$(date +%m%d-%H:%M) rank7 done (in _c)"; } >> $O/overnight3_a.txt 2>&1 &
wait
bash bb_heal.sh >> $O/overnight3_a.txt 2>&1 || true
echo "$(date +%m%d-%H:%M) OVERNIGHT3_ALL_DONE" >> $O/overnight3_a.txt
