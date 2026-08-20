#!/bin/bash
# Audit every (out_dir, route_map) pass of overnight3; re-run any that is short.
# Usage: bb_heal.sh [--fix]   (without --fix: report only)
cd /data/llmc-michal/PoLar
source /data/llmc-michal/venvs/polar/bin/activate
O=/data/llmc-michal/out
FIX=${1:-}
short=0
audit() { # outdir problems mnt imm extra map label
    local dir=$1 prob=$2 mnt=$3 imm=$4 extra=$5 map=$6 label=$7
    local exp got
    exp=$(python3 - "$map" "$prob" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
n = sum(1 for l in open(sys.argv[2]) if json.loads(l)["pid"] in m)
print(n)
PY
)
    got=$(python3 - "$map" "$dir" <<'PY'
import json, sys, glob
m = json.load(open(sys.argv[1]))
seen = set()
for f in glob.glob(f"/data/llmc-michal/out/{sys.argv[2]}/results.shard*.jsonl"):
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l)
        t = str(r["id"]).split("-test")[0].split("-fit")[0].split("-xfit")[0]
        if m.get(t) == str(r["route_id"]):
            seen.add(r["id"])
print(len(seen))
PY
)
    if [ "$got" -lt "$exp" ]; then
        short=1
        echo "SHORT $label: $got/$exp"
        if [ "$FIX" = "--fix" ]; then
            PROBLEMS=$prob OUT_DIR=$O/$dir ROUTES_FILE=pool_bag.json MAX_NEW_TOKENS=$mnt \
            NUM_SHARDS=16 STAGGER=4 EXTRA_ARGS="$extra --route_map $map" IMMEDIATE=$imm bash llmc_run.sh
        fi
    else
        echo "ok    $label: $got/$exp"
    fi
}
audit cotbag_ev data/cotbag_fit_items.jsonl 2048 0 "--cot_gold_evidence" data/map_full.json "ev:full"
audit cotbag_test data/bb_ext50_cotbag.jsonl 2048 0 "--exact_match --pred_confidence" data/map_full.json "cot:full"
audit cotbag_test_imm data/bb_ext50_cotbag.jsonl 80 1 "--exact_match --pred_confidence" data/map_full.json "imm:full"
for r in $(seq 0 14); do
    if [ "$r" -le 7 ]; then d=cotbag_test; else d=cotbag_test_b; fi
    audit $d data/bb_ext50_cotbag.jsonl 2048 0 "--exact_match --pred_confidence" data/cotbag_rank$r.json "cot:rank$r"
    audit cotbag_test_imm data/bb_ext50_cotbag.jsonl 80 1 "--exact_match --pred_confidence" data/cotbag_rank$r.json "imm:rank$r"
done
[ "$short" -eq 0 ] && echo HEAL_ALL_COMPLETE
