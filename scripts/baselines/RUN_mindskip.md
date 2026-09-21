# MindSkip / Router-Tuning (arXiv 2410.13184) — launch recipes for llmc-gpu-2

Spec frozen in `docs/baselines/README.md` (MindSkip section). Code:
`llm_depth_router/mindskip.py` (attach/detach), `scripts/baselines/mindskip_data.py`
(calibration set), `train_mindskip.py` (router-only training),
`eval_mindskip.py` (MMLU direct arm), `mindskip_smoke.py` (CPU correctness smoke).

## 0. Environment (llmc-gpu-2)

```bash
R=/data/llmc-michal/PP2
source $R/venv-tf5/bin/activate            # transformers 5.15.1 / torch 2.11
export HF_HOME=$R/hf PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
```

GPU etiquette: a second agent shares this account/tree — check foreign
`$R/out/*` dirs and `nvidia-smi` before claiming GPUs; scoped kills only.

Sanity first (CPU, ~1 min, must print `SMOKE_OK`):

```bash
python scripts/baselines/mindskip_smoke.py
```

## 1. Calibration data (once, model-independent)

```bash
python scripts/baselines/mindskip_data.py --out data/mindskip_calib.jsonl   # official mixed zip
# fallbacks: --source rebuild   (official per-dataset zips + seed-233 mix locally)
#            --source alpaca    (documented fallback: alpaca 5K)
```

5,000 messages-format samples (Llama-Pro SFT mix, seed-233 shuffle). The train
script holds out the last 100 as the val split.

## 2. Model roster

Checkpoints live under `$R/ckpts/<tag>` (fetch like `scripts/mdx/newmodels_gates.sh`
if missing — snapshot_download with safetensors/json/tokenizer patterns).

| tag (example)      | model                        | family   | N  | K=floor(N/2) | scaffold    |
|--------------------|------------------------------|----------|----|----|-------------------|
| r1_7b              | DeepSeek-R1-Distill-Qwen-7B  | qwen2    | 28 | 14 | r1                |
| llama31_8b         | Llama-3.1-8B (paper anchor)  | llama    | 32 | 16 | raw (base) / plain (instruct) |
| ministral3         | Ministral-3 (reasoning)      | ministral3 | — | — | ministral3        |
| qwen3_8b           | Qwen3-8B                     | qwen3    | 36 | 18 | qwen3             |
| olmo3_ol_*         | OLMo-3 variants              | olmo3    | 32 | 16 | (reuse the tag's existing `_direct` scaffold) |
| apertus_*/apt_*    | Apertus-8B base/inst         | apertus  | 32 | 16 | raw / plain       |
| smollm3_*/sm3_*    | SmolLM3-3B base/inst         | smollm3  | 36 | 18 | raw / smollm3     |
| gemma4             | Gemma-4                      | gemma4   | —  | —  | gemma4            |
| qwen35             | Qwen3.5 (hybrid)             | qwen3_5  | —  | —  | qwen3             |

Scaffold rule: ALWAYS reuse the scaffold of the model's existing vanilla
`*_direct` MMLU run so the MindSkip arm differs only in gating. K defaults to
`floor(N/2)` inside the code — no need to pass it.

Paper anchor check: Llama-3.1-8B MMLU 65.3 -> 65.1 (lm-harness numbers; our bed
differs in prompt, so compare deltas vs our own control arm, not absolutes).

## 3. Router training — lambda sweep {0.001, 0.01, 0.1}

One GPU per run; ~77 optimizer updates (4,900 samples / global batch 64), 1
epoch, seqlen 2048, lr 1e-5, cosine + 3% warmup, wd 0, bf16, routers-only
(~K*hidden params). ~25–40 min per run on a 7–9B; Gemma-4 ~3x.

```bash
T=r1_7b; MD=$R/ckpts/$T
for i in 0 1 2; do
  L=$(echo "0.001 0.01 0.1" | cut -d' ' -f$((i+1)))
  CUDA_VISIBLE_DEVICES=$((1+i)) HF_HUB_OFFLINE=1 nohup python scripts/baselines/train_mindskip.py \
    --model_path $MD --lambda $L --data data/mindskip_calib.jsonl \
    --out $R/out/mindskip/$T/lam$L > $R/out/mindskip/${T}_lam$L.log 2>&1 &
done
wait
```

Do NOT pass `--gradient_checkpointing` (it silences the capacity-loss gradient
under 5.15.1 checkpointing — see the script's --help; memory is not a problem
at bs=1/seqlen 2048 on these cards).

### Lambda selection (frozen procedure)

Among the three runs, keep those with `realized_capacity` in **[0.4, 0.6]**;
among those, pick the **lowest `val_ce`**. If none lands in the band, take the
run closest to the band and FLAG it in the writeup. Always report the selected
lambda and realized capacity.

```bash
python - <<'PY'
import json, glob
for f in sorted(glob.glob("/data/llmc-michal/PP2/out/mindskip/*/lam*/val_report.json")):
    r = json.load(open(f))
    band = 0.4 <= r["realized_capacity"] <= 0.6
    print(f"{f}: lam={r['lambda']} val_ce={r['val_ce']} cap={r['realized_capacity']}"
          + ("  <- in band" if band else ""))
PY
```

## 4. MMLU eval (direct arm, our bed)

Same items/prompts/sampling as the vanilla `*_direct` runs
(`data/mmlu_test.jsonl`, immediate mode, exact match, temp 0.6 / top_p 0.95,
mnt 120, `--pred_confidence`). Mask semantics: one routing decision per query,
computed on a single cache-free prompt pass and frozen for decoding;
generation itself runs cache-free (spec). Rows land in the standard
`results.shard*.jsonl` schema (+ `skip_layers`, `mindskip_capacity`,
`skip_frac`, `route_id="mindskip"`), so existing verdict scripts work.

```bash
T=r1_7b; MD=$R/ckpts/$T; SC=r1; LBEST=0.01     # from step 3
OUT=$R/out/${T}_mindskip; mkdir -p $OUT
GPUS=(1 2 3 4 5 6 7); NW=7
for w in $(seq 0 $((NW-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[w]} HF_HUB_OFFLINE=1 python scripts/baselines/eval_mindskip.py \
    --model_path $MD --routers $R/out/mindskip/$T/lam$LBEST/routers.pt \
    --problems data/mmlu_test.jsonl --out_dir $OUT \
    --max_new_tokens 120 --exact_match --pred_confidence \
    --temperature 0.6 --top_p 0.95 --scaffold $SC \
    --num_shards $NW --shard_id $w > $OUT/s$w.log 2>&1 &
done
wait; cat $OUT/results.shard*.jsonl | wc -l    # expect 980
```

Control arm: reuse the existing `${T}_direct` run if present; otherwise run the
identical command with `--no_mindskip` (no `--routers`) into `${T}_direct_ms/`
— same code path, no gating, KV cache on (bed-exact).

Quick verdict:

```bash
python - <<'PY'
import json, glob
for d in ("OUT_DIRECT", "OUT_MINDSKIP"):        # substitute paths
    rows = [json.loads(l) for f in glob.glob(f"{d}/results.shard*.jsonl") for l in open(f)]
    acc = sum(r["correct"] for r in rows) / len(rows)
    sk = [len(r.get("skip_layers", [])) for r in rows]
    print(d, f"n={len(rows)} pass@1={acc:.4f} mean_layers_skipped={sum(sk)/len(sk):.2f}")
PY
```

## 5. Cost & order

~1.5–2 GPU-h per 7–9B model for the full 3-lambda sweep + eval; Gemma ~5–8h;
whole roster ~20–30 Blackwell-h. Suggested order: Llama-3.1-8B (paper anchor)
-> DeepSeek-R1-7B -> the rest.

## Notes / gotchas

- `eval_mindskip.py` loads the model via `get_model` and runs the identity
  custom path — run the bit-exact family smoke (newmodels_gates.sh pattern)
  once per NEW family before trusting numbers.
- Sequence-level routing means batch size 1 everywhere (train micro-bs and
  eval are already bs=1); padding would contaminate the mean-pool.
- Gemma-4: the MindSkip module is `layer.mindskip_gate` — the MoE `layer.router`
  is untouched. Qwen3.5: every token mixer (self_attn AND linear_attn) in the
  MoD span is gated.
- `--no_freeze_mask` on eval recomputes the mask each cache-free decode step
  (ablation only; masks can flip mid-generation).
