#!/bin/bash
# Final night shape: cot2048 gets the freed cot512 shards (16); pilot keeps 8+8.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
loop() { # dir problems routes extra imm mnt expected shards
    local dir=$1 prob=$2 routes=$3 extra=$4 imm=$5 mnt=$6 exp=$7 ns=$8 n try
    for try in 1 2 3 4 5 6; do
        n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
        [[ "${n}" -ge "${exp}" ]] && { echo "$(date +%H:%M) OK ${dir}: ${n}/${exp}"; return 0; }
        echo "$(date +%H:%M) run ${dir} try${try}: ${n}/${exp}"
        PROBLEMS="${prob}" OUT_DIR="${O}/${dir}" ROUTES_FILE="${routes}" \
        MAX_NEW_TOKENS="${mnt}" NUM_SHARDS="${ns}" STAGGER=5 EXTRA_ARGS="${extra}" IMMEDIATE="${imm}" \
        bash llmc_run.sh
    done
}
{
loop bbc_fit data/bbc_pilot_fit5.jsonl pool_arc_oneshot.json "--cot_gold_evidence" 0 2048 5760 8 &
loop bbc_test data/bbc_pilot_test.jsonl pool_arc_oneshot.json "--cot_gold_evidence" 0 2048 4608 8 &
loop ext50_cot2048 data/bb_ext50_test.jsonl pool_full_only.json "--exact_match" 0 2048 5057 16 &
wait
echo "$(date +%H:%M) NIGHT3_DONE"
} >> ${O}/night3_status.txt 2>&1
