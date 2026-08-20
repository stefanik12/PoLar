#!/bin/bash
# Final pilot shape: fit extended back to 10 demos/task (original file), test as-is.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
loop() { local dir=$1 prob=$2 exp=$3 ns=$4 n try
    for try in 1 2 3 4 5; do
        n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
        [[ "${n}" -ge "${exp}" ]] && { echo "$(date +%H:%M) OK ${dir}: ${n}/${exp}"; return 0; }
        echo "$(date +%H:%M) run ${dir} try${try}: ${n}/${exp}"
        PROBLEMS="${prob}" OUT_DIR="${O}/${dir}" ROUTES_FILE=pool_arc_oneshot.json \
        MAX_NEW_TOKENS=2048 NUM_SHARDS="${ns}" STAGGER=5 EXTRA_ARGS="--cot_gold_evidence" IMMEDIATE=0 \
        bash llmc_run.sh
    done
}
{
loop bbc_fit  data/bbc_pilot_fit.jsonl  11520 16 &
loop bbc_test data/bbc_pilot_test.jsonl  4608 16 &
wait
echo "$(date +%H:%M) NIGHT4_DONE"
} >> ${O}/night4_status.txt 2>&1
