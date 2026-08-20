#!/bin/bash
# Extended-test arm for the pilot: routed CoT-2048 on up to 50 queries/task,
# routes from data/cotpp_map.json (rebuilt as more pilot fits complete).
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
for try in 1 2 3 4 5; do
    exp=$(python3 -c "
import json
m = json.load(open(\"data/cotpp_map.json\"))
n = sum(1 for l in open(\"data/bb_ext50_pilot.jsonl\") if json.loads(l)[\"pid\"] in m)
print(n)")
    n=$(cat "${O}/bbc_ext_cotpp"/results.shard*.jsonl 2>/dev/null | wc -l)
    [[ "${n}" -ge "${exp}" ]] && { echo "$(date +%H:%M) OK bbc_ext_cotpp: ${n}/${exp}"; break; }
    echo "$(date +%H:%M) run bbc_ext_cotpp try${try}: ${n}/${exp}"
    PROBLEMS=data/bb_ext50_pilot.jsonl OUT_DIR="${O}/bbc_ext_cotpp" ROUTES_FILE=pool_arc_oneshot.json \
    MAX_NEW_TOKENS=2048 NUM_SHARDS=8 STAGGER=5 \
    EXTRA_ARGS="--exact_match --route_map data/cotpp_map.json" IMMEDIATE=0 \
    bash llmc_run.sh
done >> ${O}/cotpp_ext_status.txt 2>&1
