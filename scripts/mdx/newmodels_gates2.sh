#!/bin/bash
# Vanilla MMLU baselines (gates package: direct 980 + idev 490) for Apertus-8B and
# SmolLM3-3B, base + instruct each. Bit-exact port smoke per family first.
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
O=$R/out; S=$O/newmodels_status.txt
GPUS=(1 2 3 4 5 6 7); NW=7
log(){ echo "$(date +%m%d-%H:%M) [newm] $1" >> $S; }

# tag | repo | scaffold | depth | sampling
# tag | repo | scaffold | depth | gpu list (parallel, dedicated GPUs per config)
CFGS="
apt_base|swiss-ai/Apertus-8B-2509|raw|32|1 2
apt_inst|swiss-ai/Apertus-8B-Instruct-2509|plain|32|3 4
sm3_base|HuggingFaceTB/SmolLM3-3B-Base|raw|36|5
sm3_inst|HuggingFaceTB/SmolLM3-3B|smollm3|36|6 7
"
SAMP="--temperature 0.6 --top_p 0.95"

one_config() {
  IFS='|' read -r T REPO SC D GL <<< "$1"
  set -- $GL; GPUSET=("$@"); NW=${#GPUSET[@]}
  MD=$R/ckpts/${T/apt_/apertus_}; MD=${MD/sm3_/smollm3_}
  [ -f $MD/config.json ] || HF_HUB_OFFLINE=0 python - "$REPO" "$MD" <<PY
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
    allow_patterns=["*.safetensors*","*.json","*.model","*.jinja","tokenizer*","*.txt"])
PY
  log "$T fetched -> $MD (GPUs ${GPUSET[*]})"
  CUDA_VISIBLE_DEVICES=${GPUSET[0]} HF_HUB_OFFLINE=1 python - "$MD" "$D" <<'PY' > $O/${T}_smoke.log 2>&1
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MD, D = sys.argv[1], int(sys.argv[2])
tok = AutoTokenizer.from_pretrained(MD)
row = json.loads(open("data/mmlu_test.jsonl").readline())
text = row["question"] + "\n\nGive the final answer directly within \\boxed{}.\n\nThe final answer is \\boxed{"
ids = tok(text, return_tensors="pt").input_ids.cuda()
stock = AutoModelForCausalLM.from_pretrained(MD, torch_dtype="auto").cuda().eval()
with torch.no_grad():
    ls = stock(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
del stock; torch.cuda.empty_cache()
from llm_depth_router.model import get_model, setup_custom_path
m = get_model(MD, device="cuda").eval()
setup_custom_path(m, list(range(D)))
with torch.no_grad():
    lp = m(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
d = (ls - lp).abs().max().item()
print(f"identity max|dlogit| = {d:.2e}")
assert d < 1e-2
setup_custom_path(m, list(range(D)) + list(range(D - 4, D)))
with torch.no_grad():
    m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=5,
               do_sample=False, use_cache=False, pad_token_id=tok.pad_token_id or 0)
print("SMOKE_OK")
PY
  grep -q SMOKE_OK $O/${T}_smoke.log || { log "$T SMOKE FAILED: $(tail -1 $O/${T}_smoke.log)"; return 1; }
  log "$T smoke: $(grep 'dlogit' $O/${T}_smoke.log)"
  python - "$D" <<PY
import json, sys
subs = sorted({json.loads(l)["pid"] for l in open("data/mmlu_fit.jsonl")})
json.dump({s: "full" for s in subs}, open("data/${T}_idmap.json", "w"))
json.dump([{"id": "full", "type": "full", "path": list(range(int(sys.argv[1])))}], open("pool_${T}_full.json", "w"))
PY
  run(){ local OUT=$1 PROB=$2 MAP=$3 MNT=$4; shift 4
    mkdir -p $O/$OUT
    for w in $(seq 0 $((NW-1))); do
      CUDA_VISIBLE_DEVICES=${GPUSET[w]} HF_HUB_OFFLINE=1 python compare_programs.py --model_path $MD \
        --problems $PROB --out_dir $O/$OUT --routes_file pool_${T}_full.json $MAP \
        --max_new_tokens $MNT --immediate --exact_match --scaffold $SC "$@" \
        --num_shards $NW --shard_id $w > $O/$OUT/s$w.log 2>&1 &
    done
    wait
    log "$OUT done: $(cat $O/$OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows"
  }
  run ${T}_direct data/mmlu_test.jsonl "" 120 --pred_confidence $SAMP
  run ${T}_idev data/mmlu_fit.jsonl "--route_map data/${T}_idmap.json" 16 --gold_evidence
  log "$T ALL DONE"
}
echo "$CFGS" | grep -v '^$' | while read -r line; do one_config "$line" & done
wait
log "NEWMODELS_GATES_DONE"
