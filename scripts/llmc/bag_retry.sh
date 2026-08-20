#!/bin/bash
# 50 independent bagged MCTS searches, 2 concurrent per GPU.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
export HF_HOME=/data/llmc-michal/hf_cache TMPDIR=/data/llmc-michal/tmp PYTHONPATH=/data/llmc-michal/PoLar
O=/data/llmc-michal/out/bbm_bag
mkdir -p "$O"
i=0
while IFS=$'\t' read -r t c ids; do
    out="$O/mcts_${t}_${c}.json"
    [ -s "$out" ] && continue
    while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 10; done
    CUDA_VISIBLE_DEVICES=$(((i+3) % 8)) python bbm_mcts.py --task "$t" --rollouts 150 \
        --fit_file "data/bb_multi_k10_fit_items.jsonl,data/bb_xfit.jsonl" \
        --item_ids "$ids" --seed $((100 + i)) --out "$out" > "$O/${t}_${c}.log" 2>&1 &
    i=$((i+1)); sleep 3
done < data/bag_runs.tsv
wait
echo "$(date +%H:%M) BAG_DONE"
