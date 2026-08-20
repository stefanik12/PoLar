#!/bin/bash
# Detached tail: wait for all 150 searches, then pool -> OOB evidence -> maps -> decodes.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
until [ "$(ls ${O}/bbm_bag/mcts_*.json 2>/dev/null | wc -l)" -ge 150 ]; do sleep 60; done
python3 bag_oob.py --stage pool
# OOB evidence: all unique winners on all labeled items of the 10 tasks
for try in 1 2 3; do
    exp=$(python3 -c "
import json
pool = json.load(open(\"pool_bag.json\"))
items = sum(1 for f in (\"data/bb_multi_k10_fit_items.jsonl\",\"data/bb_xfit.jsonl\") for l in open(f))
print(len(pool) * items)")
    n=$(cat ${O}/bag_oob_ev/results.shard*.jsonl 2>/dev/null | wc -l)
    [ "$n" -ge "$exp" ] && break
    python3 -c "
import json
rows = [l for f in (\"data/bb_multi_k10_fit_items.jsonl\",\"data/bb_xfit.jsonl\") for l in open(f)]
open(\"data/bag_oob_items.jsonl\",\"w\").writelines(rows)"
    PROBLEMS=data/bag_oob_items.jsonl OUT_DIR=${O}/bag_oob_ev ROUTES_FILE=pool_bag.json \
    MAX_NEW_TOKENS=80 NUM_SHARDS=12 STAGGER=4 EXTRA_ARGS="--gold_evidence" IMMEDIATE=1 bash llmc_run.sh
done
python3 bag_oob.py --stage maps
NR=$(ls data/bag_rank*.json | wc -l)
for ((r=0; r<NR; r++)); do
  PROBLEMS=data/bb_ext50_test.jsonl OUT_DIR=${O}/bb_bag_rank$r ROUTES_FILE=pool_bag.json \
  MAX_NEW_TOKENS=80 NUM_SHARDS=12 STAGGER=4 EXTRA_ARGS="--exact_match --route_map data/bag_rank$r.json" IMMEDIATE=1 \
  bash llmc_run.sh
done
echo BAG_PIPELINE_DONE
