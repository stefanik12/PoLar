#!/bin/bash
# Master: wait for model, run all remaining workloads sequentially (with retries),
# then write the final report. Everything under /data/llmc-michal.
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
export HF_HOME=/data/llmc-michal/hf_cache TMPDIR=/data/llmc-michal/tmp PYTHONPATH=/data/llmc-michal/PoLar
O=/data/llmc-michal/out
until python -c "from huggingface_hub import snapshot_download; snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', local_files_only=True)" 2>/dev/null; do sleep 60; done
run_until() { # dir problems expected max_new extra immediate
    local dir=$1 prob=$2 exp=$3 mnt=$4 extra=$5 imm=$6 n try
    for try in 1 2 3; do
        n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
        [[ "${n}" -ge "${exp}" ]] && { echo "OK ${dir}: ${n}/${exp}"; return 0; }
        echo "RUN ${dir} (try ${try}): ${n}/${exp}"
        PROBLEMS="${prob}" OUT_DIR="${O}/${dir}" ROUTES_FILE=$7 MAX_NEW_TOKENS="${mnt}" \
        NUM_SHARDS=16 EXTRA_ARGS="${extra}" IMMEDIATE="${imm}" bash llmc_run.sh
    done
    n=$(cat "${O}/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
    echo "GAVE-UP ${dir}: ${n}/${exp}"
}
{
run_until bb_multi_fit  data/bb_multi_k10_fit.jsonl  108480 80 "--gold_evidence" 1 pool_arc_oneshot.json
run_until bb_multi_test data/bb_multi_k10_test.jsonl  43392 80 "--exact_match"   1 pool_arc_oneshot.json
run_until bb_lf_cot2048 data/bb_fitdemos_lf_k10_test.jsonl 1000 2048 "--exact_match" 0 pool_full_only.json
run_until bb_lf_cot512  data/bb_fitdemos_lf_k10_test.jsonl 1000  512 "--exact_match" 0 pool_full_only.json
echo; echo "################ cmp_math readout (BB all-tasks, k=10) ################"
python3 cmp_math.py --prep_fit data/bb_multi_k10_fit.jsonl --prep_test data/bb_multi_k10_test.jsonl \
  --fit_dir ${O}/bb_multi_fit --test_dir ${O}/bb_multi_test --n_fit 10 --n_test 4 2>&1
echo; echo "################ per-task CSV ################"
python3 bb_multi_csv.py --fit_dir ${O}/bb_multi_fit --test_dir ${O}/bb_multi_test --out ${O}/bb_multi_per_task.csv 2>&1
echo; echo "################ CoT summary (list_functions) ################"
python3 - <<'PY'
import json, glob
for d in ("bb_lf_cot512","bb_lf_cot2048"):
    rows=[json.loads(l) for f in glob.glob(f"/data/llmc-michal/out/{d}/results.shard*.jsonl") for l in open(f) if l.strip()]
    n=len(rows)
    if n: print(f"{d}: n={n} acc={sum(r['correct'] for r in rows)/n:.3f} hit_cap={sum(r['hit_cap'] for r in rows)/n:.2f} forced={sum(r.get('n_forced',0) for r in rows)/n:.2f}")
PY
} > ${O}/bb_multi_final_report.txt.tmp 2>&1 && mv ${O}/bb_multi_final_report.txt.tmp ${O}/bb_multi_final_report.txt
