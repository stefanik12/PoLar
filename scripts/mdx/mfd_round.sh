#!/bin/bash
# One audit round for the math-fitdemos experiment: count records per OUT_DIR,
# resubmit (resume-mode) any decode job that ended short, report completeness.
# Exits 0 when every dir is complete, 1 when work remains (resubmitted or queued).
set -uo pipefail
cd "${HOME}/PoLar"

HF=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache
remaining=0

check() {  # dir problems expected extra_args tag
    local dir=$1 problems=$2 expected=$3 extra=$4 tag=$5
    local n
    n=$(cat "${HOME}/polar_out/${dir}"/results.shard*.jsonl 2>/dev/null | wc -l)
    if [[ "${n}" -ge "${expected}" ]]; then
        echo "OK   ${dir}: ${n}/${expected}"
        return 0
    fi
    remaining=1
    if squeue -u "${USER}" -h -o "%j" | grep -q "0371_mfd_${tag}"; then
        echo "RUN  ${dir}: ${n}/${expected} (job still queued/running)"
        return 0
    fi
    echo "RESUB ${dir}: ${n}/${expected} -> resubmitting (resume fills the gap)"
    HF_CACHE_DIR="${HF}" PROBLEMS="${problems}" OUT_DIR="${HOME}/polar_out/${dir}" \
    ROUTES_FILE=pool_arc_oneshot.json TEMPERATURE=0 IMMEDIATE=1 MAX_NEW_TOKENS=16 \
    NUM_SHARDS=8 EXTRA_ARGS="${extra}" \
    sbatch --job-name="0371_mfd_${tag}" --gpus-per-node=4 --cpus-per-task=32 \
        --mem=180G --time=2:00:00 \
        --output="${HOME}/polar_out/logs/%x_%j.out" \
        --error="${HOME}/polar_out/logs/%x_%j.err" \
        scripts/mdx/wrap_compare.sh
}

for DS in gsm1k gsm8k; do
    check "math_fitdemos_${DS}_fit"  "data/math_fitdemos_${DS}_fit.jsonl"     115200 "--gold_evidence" "${DS}_fit"
    check "math_fitdemos_${DS}_test" "data/math_fitdemos_${DS}_test.jsonl"     38400 ""                "${DS}_test"
    check "math_zeroshot_${DS}"      "data/math_fitdemos_${DS}_targets.jsonl"  19200 ""                "${DS}_zs"
done

if [[ "${remaining}" -eq 0 ]]; then
    echo "ALL_COMPLETE"
    exit 0
fi
exit 1
