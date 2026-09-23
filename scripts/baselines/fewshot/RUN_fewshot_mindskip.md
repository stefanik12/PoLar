# MindSkip few-shot calibration — per-model launch recipes (llmc-gpu-2)

Few-shot per-domain baseline branch: routers trained NOT on the 5,000-sample
Llama-Pro mix but on the 490 MMLU fit items (49 subjects x 10 leave-one-demo-out,
`data/mmlu_fit.jsonl`; question text already contains the in-context demos, gold
answer text as the assistant turn). One router set per model, trained jointly
across all 49 subjects. Everything else (code, hypers, selection rule, eval bed)
is identical to the transfer row (`scripts/baselines/RUN_mindskip.md`).

## 0. Environment

```bash
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate            # transformers 5.15.1 / torch 2.11
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 PYTHONPATH=$R/PoLar \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
```

GPU etiquette: a second agent shares this account/tree — check foreign
`$R/out/*` dirs and `nvidia-smi` before claiming GPUs; scoped kills only.

## 1. Calibration data (once, model-independent)

```bash
python scripts/baselines/fewshot/mindskip_fs_data.py \
  --fit_file data/mmlu_fit.jsonl --out data/mindskip_fs_calib.jsonl
```

490 messages-format samples, deterministically shuffled (seed 233) so the
train script's tail val split is subject-mixed (last 50 rows cover ~40
subjects) instead of holding 5 whole subjects out of training. Expect
`[out] ... 490 samples, 49 subjects, items/subject=[10]`.

## 2. Model roster (all checkpoints cached in $HF_HOME)

| tag  | model                                    | N  | scaffold        | sampling                        | system prompt |
|------|------------------------------------------|----|-----------------|---------------------------------|---------------|
| ds   | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B  | 28 | r1              | temp 0.6, top_p 0.95            | —             |
| lm8  | meta-llama/Llama-3.1-8B-Instruct         | 32 | plain           | temp 0.6, top_p 0.9             | LM8_SYS (below) |
| min3 | mistralai/Ministral-3-8B-Reasoning-2512  | 34 | ministral3_sys  | temp 0.7, top_p 0.95            | MIN3_SYS (below) |
| q3   | Qwen/Qwen3-8B                            | 36 | qwen3           | temp 0.7, top_p 0.8, top_k 20   | —             |
| q35  | Qwen/Qwen3.5-9B                          | 32 | qwen3           | temp 0.7, top_p 0.8, top_k 20   | —             |
| gm26 | google/gemma-4-26B-A4B-it                | 30 | gemma4          | temp 1.0, top_p 0.95, top_k 64  | —             |
| gm31 | google/gemma-4-31B-it                    | 60 | gemma4          | temp 1.0, top_p 0.95, top_k 64  | —             |

(scaffold/sampling/system prompts mirror `scripts/mdx/mindskip_eval.sh`; Gemma
settings mirror the relocated `gpu2_gemma_msk.sh` run.)

```bash
LM8_SYS="Answer with the exact text of the correct answer option, copied verbatim. Never answer with just the option letter and never paraphrase the option."
MIN3_SYS="You are a helpful assistant. Answer the question directly and concisely with the final answer only. Do not show your reasoning."
```

## 3. Router training — lambda sweep {0.001, 0.01, 0.1}, 10 epochs

Same frozen hypers as the transfer row (lr 1e-5, cosine + 3% warmup, wd 0,
global batch 64, seqlen 2048, bf16, routers-only, K=floor(N/2) default) with
two few-shot accommodations, both plain CLI flags — `train_mindskip.py` is
UNCHANGED:

- `--epochs 10`: 440 train x 10 / 64 = 69 optimizer updates (~ the paper's
  ~77 steps; use `--epochs 11` -> 76 updates if the driver wants to match
  exactly). Warmup = int(0.03*69) = 2 updates; the trailing partial
  accumulation window (48 micro-steps) is flushed by the script.
- `--val_samples 50`: the 490-row corpus can't spare the default 100; the last
  50 (subject-mixed, see step 1) become the val split -> 440 train rows.

Do NOT pass `--gradient_checkpointing` for ANY model, Gemma included: under
transformers 5.15.1 checkpointing the capacity-loss gradient is inert (see the
script's --help). The old `gpu2_gemma_msk.sh` used it only because those runs
predate the capacity fix; on this host's 97GB cards gemma-4-26B/31B fit at
bs=1 / seqlen 2048 without it.

One GPU per run; a 7–9B lambda takes ~30–45 min (10 epochs but only 69
updates), Gemma ~3x.

```bash
run_train(){ # TAG MODEL GPU
  local TAG=$1 M=$2 G=$3
  for L in 0.001 0.01 0.1; do
    OUT=$R/out/mindskip_fs/${TAG}_lam$L; mkdir -p $OUT
    CUDA_VISIBLE_DEVICES=$G python scripts/baselines/train_mindskip.py \
      --model_path "$M" --lambda $L --data data/mindskip_fs_calib.jsonl \
      --epochs 10 --val_samples 50 \
      --out $OUT > $OUT/train.log 2>&1
  done
}
run_train ds   deepseek-ai/DeepSeek-R1-Distill-Qwen-7B  0 &
run_train lm8  meta-llama/Llama-3.1-8B-Instruct         1 &
run_train min3 mistralai/Ministral-3-8B-Reasoning-2512  2 &
run_train q3   Qwen/Qwen3-8B                            3 &
run_train q35  Qwen/Qwen3.5-9B                          4 &
run_train gm26 google/gemma-4-26B-A4B-it                5 &
run_train gm31 google/gemma-4-31B-it                    6 &
wait
```

(Adjust GPU ids to whatever is actually free; the sweep is embarrassingly
parallel — 3 lambdas of one model on 3 GPUs works too.)

### Lambda selection (frozen — same rule as the transfer row)

Keep runs with `realized_capacity` in **[0.4, 0.6]**; among those pick the
**lowest `val_ce`**. If none lands in the band, take the run closest to the
band and FLAG it. Always report selected lambda + realized capacity.

```bash
python - <<'PY'
import json, glob
for f in sorted(glob.glob("/data/llmc-michal/PP2/out/mindskip_fs/*/val_report.json")):
    r = json.load(open(f))
    band = 0.4 <= r["realized_capacity"] <= 0.6
    print(f"{f}: lam={r['lambda']} val_ce={r['val_ce']} cap={r['realized_capacity']}"
          + ("  <- in band" if band else ""))
PY
```

## 4. MMLU eval — `eval_mindskip.py` UNCHANGED, per-model scaffold/sampling

Same bed as every arm: `data/mmlu_test.jsonl` (980 rows), exact match,
`--pred_confidence`, max_new_tokens 120 (default). Substitute each model's
selected lambda for `LBEST`.

```bash
run_arm(){ # TAG MODEL SCAFFOLD LBEST GPUa GPUb SAMP...
  local TAG=$1 M=$2 SC=$3 LB=$4 GA=$5 GB=$6; shift 6
  local OUT=$R/out/mskarm_fs_$TAG; mkdir -p $OUT
  for i in 0 1; do
    g=$([ $i -eq 0 ] && echo $GA || echo $GB)
    CUDA_VISIBLE_DEVICES=$g python scripts/baselines/eval_mindskip.py \
      --model_path "$M" --routers $R/out/mindskip_fs/${TAG}_lam$LB/routers.pt \
      --problems data/mmlu_test.jsonl --out_dir $OUT --scaffold $SC \
      --exact_match --pred_confidence "$@" \
      --num_shards 2 --shard_id $i > $OUT/s$i.log 2>&1 &
  done
  wait
  echo "mskarm_fs_$TAG: $(cat $OUT/results.shard*.jsonl 2>/dev/null | wc -l) rows (expect 980)"
}

run_arm ds   deepseek-ai/DeepSeek-R1-Distill-Qwen-7B r1             $LBEST_DS   0 1 --temperature 0.6 --top_p 0.95
run_arm lm8  meta-llama/Llama-3.1-8B-Instruct        plain          $LBEST_LM8  2 3 --temperature 0.6 --top_p 0.9  --system_prompt "$LM8_SYS"
run_arm min3 mistralai/Ministral-3-8B-Reasoning-2512 ministral3_sys $LBEST_MIN3 4 5 --temperature 0.7 --top_p 0.95 --system_prompt "$MIN3_SYS"
run_arm q3   Qwen/Qwen3-8B                           qwen3          $LBEST_Q3   6 7 --temperature 0.7 --top_p 0.8  --top_k 20
run_arm q35  Qwen/Qwen3.5-9B                         qwen3          $LBEST_Q35  0 1 --temperature 0.7 --top_p 0.8  --top_k 20
run_arm gm26 google/gemma-4-26B-A4B-it               gemma4         $LBEST_GM26 2 3 --temperature 1.0 --top_p 0.95 --top_k 64
run_arm gm31 google/gemma-4-31B-it                   gemma4         $LBEST_GM31 4 5 --temperature 1.0 --top_p 0.95 --top_k 64
```

Control arms: reuse the existing vanilla `*_direct` runs (or the transfer-row
`mskarm_$TAG` dirs for the transfer-vs-few-shot delta); do not rerun.

Quick verdict (per arm):

```bash
python - <<'PY'
import json, glob
for d in sorted(glob.glob("/data/llmc-michal/PP2/out/mskarm_fs_*")):
    rows = [json.loads(l) for f in glob.glob(f"{d}/results.shard*.jsonl") for l in open(f)]
    if not rows: continue
    acc = sum(r["correct"] for r in rows) / len(rows)
    sk = [len(r.get("skip_layers", [])) for r in rows]
    print(d, f"n={len(rows)} pass@1={acc:.4f} mean_layers_skipped={sum(sk)/len(sk):.2f}")
PY
```

## Notes

- Truncation: fit questions embed 9 demos; at seqlen 2048 a handful of rows in
  long-form subjects may truncate past the assistant span and be dropped by the
  official filter (`skipped` in train_log). Check `skipped` in the train log /
  `val_samples` in val_report.json per model; flag if > a few %.
- Sequence-level routing = bs 1 everywhere (already the case).
- Report row: "MindSkip-FS" — selected lambda, realized capacity, val CE,
  pass@1, mean layers skipped, next to the transfer-row MindSkip numbers.
