#!/bin/bash
# 10 per-task MCTS searches, one process per GPU slot, staggered.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
export HF_HOME=/data/llmc-michal/hf_cache TMPDIR=/data/llmc-michal/tmp PYTHONPATH=/data/llmc-michal/PoLar
mkdir -p /data/llmc-michal/out/bbm_mcts
i=0
for t in $(cat mcts_tasks.txt); do
    out=/data/llmc-michal/out/bbm_mcts/mcts_${t}.json
    [ -s "$out" ] && { echo "skip $t (done)"; continue; }
    CUDA_VISIBLE_DEVICES=$((i % 8)) python bbm_mcts.py --task "$t" --rollouts 300 \
        --out "$out" > /data/llmc-michal/out/bbm_mcts/${t}.log 2>&1 &
    i=$((i+1)); sleep 6
done
wait
echo "$(date +%H:%M) MCTS_ALL_DONE"
