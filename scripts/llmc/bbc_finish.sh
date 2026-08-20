#!/bin/bash
# PP-x-CoT pilot: run fit-evidence and test sweeps CONCURRENTLY (both files are
# ordered by task, so per-task comparisons materialize incrementally).
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
one() { # dir problems expected
    local dir=$1 prob=$2 exp=$3 n try
    for try in 1 2 3; do
        n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
        [[ "${n}" -ge "${exp}" ]] && { echo "OK ${dir}: ${n}/${exp}"; return 0; }
        PROBLEMS="${prob}" OUT_DIR="${O}/${dir}" ROUTES_FILE=pool_arc_oneshot.json \
        MAX_NEW_TOKENS=2048 NUM_SHARDS=16 STAGGER=4 EXTRA_ARGS="--cot_gold_evidence" IMMEDIATE=0 \
        bash llmc_run.sh
    done
}
{
one bbc_fit  data/bbc_pilot_fit.jsonl  11520 &
P1=$!
one bbc_test data/bbc_pilot_test.jsonl  4608 &
P2=$!
wait $P1 $P2
echo DONE
} > ${O}/bbc_status.txt 2>&1
