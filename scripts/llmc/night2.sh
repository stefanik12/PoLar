#!/bin/bash
# Rebalanced night plan: 4 concurrent streams, 8 shards each (4/GPU total).
#  A pilot fit (5 demos/task now)   B pilot test
#  C ext50_cot512 (full 113)        D ext50_cot2048 (subset-first ordering)
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
loop() { # dir problems routes extra imm mnt expected
    local dir=$1 prob=$2 routes=$3 extra=$4 imm=$5 mnt=$6 exp=$7 n try
    for try in 1 2 3 4 5; do
        n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
        [[ "${n}" -ge "${exp}" ]] && { echo "$(date +%H:%M) OK ${dir}: ${n}/${exp}"; return 0; }
        echo "$(date +%H:%M) run ${dir} try${try}: ${n}/${exp}"
        PROBLEMS="${prob}" OUT_DIR="${O}/${dir}" ROUTES_FILE="${routes}" \
        MAX_NEW_TOKENS="${mnt}" NUM_SHARDS=8 STAGGER=5 EXTRA_ARGS="${extra}" IMMEDIATE="${imm}" \
        bash llmc_run.sh
    done
}
{
loop bbc_fit data/bbc_pilot_fit5.jsonl pool_arc_oneshot.json "--cot_gold_evidence" 0 2048 5760 &
loop bbc_test data/bbc_pilot_test.jsonl pool_arc_oneshot.json "--cot_gold_evidence" 0 2048 4608 &
loop ext50_cot512 data/bb_ext50_test.jsonl pool_full_only.json "--exact_match" 0 512 5057 &
loop ext50_cot2048 data/bb_ext50_test.jsonl pool_full_only.json "--exact_match" 0 2048 5057 &
wait
echo "$(date +%H:%M) NIGHT2_DONE"
} >> ${O}/night2_status.txt 2>&1
