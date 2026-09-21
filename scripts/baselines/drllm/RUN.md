# Dr.LLM baseline (arXiv:2510.12773) — launch plan

Pipeline (per model): **label_gen → features → train_router → eval_mmlu**.
Frozen decisions in `docs/baselines/README.md` (Dr.LLM section). Official code
reference cloned at `/tmp/drllm/repo`; `prompts.py` here is their file verbatim.

Shared module: `llm_depth_router/drllm.py` (RouterBlock, W=8 window pooling,
focal loss + effective-number weights, path↔labels, the `LayerRouterDriver`
that executes teacher-forced/routed passes on top of our per-family patches,
mathruler-equivalent grading).

Booby-trap resolutions (vs their released modeling files): plain **argmax**
decisions (no `router_penalty` interpolation), **single-pass routing** (decide
once on the prompt prefill, freeze the realized path for decode — never
re-decide per decode step), routers trained from cached features
(gradient-equivalent, ~25x cheaper than their SFTTrainer loop).

## 0. Model roster

| model | L | label scaffold | `--force_instruct` | eval scaffold | where |
|---|---|---|---|---|---|
| deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | 28 | `r1` | `instruct` (their name heuristic calls it base) | `r1` | mdx A100 |
| Qwen/Qwen3-8B | 36 | `qwen3` | auto | `qwen3` | mdx A100 |
| meta-llama/Llama-3.1-8B-Instruct | 32 | `none` | auto | `plain` | mdx A100 |
| swiss-ai/Apertus-8B-Instruct-2509 | 32 | `none` | auto | `plain` | mdx A100 |
| HuggingFaceTB/SmolLM3-3B | 36 | `smollm3` | `instruct` | `smollm3` | mdx A100 |
| allenai/Olmo-3-7B-Instruct | 32 | `none` | auto | `plain` | mdx A100 |
| Qwen/Qwen3.5-9B | 32 | `qwen3_5` | auto | `qwen3` | mdx A100 |
| mistralai/Ministral-3-8B-Reasoning-2512 | 34 | `ministral3` | `instruct` | `ministral3` | mdx A100 |
| google/gemma-4-26B-A4B-it | 30 | `gemma4` | `instruct` | `gemma4` | llmc gpu (96G) |
| google/gemma-4-31B-it | 60 | `gemma4` | `instruct` | `gemma4` | llmc gpu (96G) |

8B bf16 fits a 40G A100 (label gen is generation-bound, seq ≤ ~1k + 15 new
tokens). Gemma models go to llmc-gpu-1 (Blackwell 96G); Gemma-4-31B on mdx
would need `POLAR_DEVICE_MAP=auto` over 2 GPUs — prefer llmc.

Label scaffold notes: `none` = their exact `prepare_prompt`. The non-`none`
entries close/disable the model's forced reasoning block (R1 `<think>`,
Ministral `[THINK]`, SmolLM3/Qwen3 `enable_thinking`) so a 10–15-token greedy
continuation can even emit `Answer: X` / `\boxed{…}`; without this the reward
is structurally 0 and no labels are mined. This is OUR extension knob — record
the scaffold used (it is stored in every label row and replayed by features.py).

## 1. Environment

- transformers **5.15.1** venv (llmc: `source /data/llmc-michal/PP2/venv-tf5/bin/activate`;
  mdx: the tf5 venv used by the gm31/newmodels runs). `PYTHONPATH=<repo>` .
- `mathruler` is optional: if importable it is used for DART grading verbatim;
  otherwise the vendored equivalent (last balanced `\boxed{}` + dart_math
  `EvaluatorMath.eq` in a Pebble worker with a 15 s hard timeout) kicks in.
  To match the paper exactly, `pip install mathruler` into the venv.
- Compute nodes have no internet (mdx): pre-download on the login node —
  `python -c "from datasets import load_dataset as l; l('allenai/ai2_arc','ARC-Easy'); l('allenai/ai2_arc','ARC-Challenge'); l('hkust-nlp/dart-math-pool-math')"`
  then run everything with `HF_HUB_OFFLINE=1`.

## 2. Stage 1 — MCTS labels (the expensive stage)

4k samples/model: arc_easy 400 + arc_challenge 600 + dart-1..5
200/400/600/800/1000, ≥30% improved-cases replacement, N_s=50 with their
early stops, seed 42. 8-way sharded (one GPU per shard, chunked data,
per-shard quota = ceil(quota/8)):

```bash
M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
O=$OUT/drllm_labels/r1d7b
for w in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$w HF_HUB_OFFLINE=1 python scripts/baselines/drllm/label_gen.py \
    --model_path $M --out_dir $O --datasets all \
    --scaffold r1 --force_instruct instruct \
    --shard $w --num_shards 8 > $O/labelgen.s$w.log 2>&1 &
done; wait
```

On mdx submit the same inner loop through the apptainer sbatch wrapper
(`scripts/mdx/wrap_generate_mcts.sh` pattern, `--gpus-per-node=8`).

Smoke first (one GPU, ~10 min):
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/baselines/drllm/label_gen.py \
  --model_path $M --out_dir $O/smoke --datasets arc_easy,dart-3 \
  --scaffold r1 --force_instruct instruct --limit 16 --quota_frac 0.01
```
Gate: labels.*.jsonl non-empty; check the results JSON's `original_accuracy`
is sane vs the model's known ARC accuracy, and that `improved_cases` > 0
appears within the visited budget. If every reward is 0, the scaffold is wrong
for this family — fix the scaffold, do not lower the bar.

Slices are skipped if their results JSON already exists → rerun the same
command to resume after preemption. Cost anchor: ≤50 sims/sample with
memoization + early stop ≈ 15–40 short generations/sample; ~8–15 GPU-h per
7–9B model over 8 shards, Gemma ~30–55 h.

## 3. Stage 2 — teacher-forced features

One forward per labeled sample (prompt only, bs=1, use_cache=False), captures
the (L, 8, d) fp16 block per sample (~2.4 MB at L=36, d=4096 → ~9.5 GB per
model in total; shards hold 1/N each):

```bash
for w in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$w python scripts/baselines/drllm/features.py \
    --model_path $M --labels "$O/labels.*.jsonl" \
    --out_dir $OUT/drllm_feats/r1d7b --shard $w --num_shards 8 \
    > $OUT/drllm_feats/r1d7b/feat.s$w.log 2>&1 &
done; wait
```
~1–2 GPU-h per model (4k prompt prefills).

## 4. Stage 3 — router training (single GPU, minutes)

```bash
python scripts/baselines/drllm/train_router.py \
  --features "$OUT/drllm_feats/r1d7b/features.*.pt" \
  --out_dir $OUT/drllm_routers/r1d7b
```
Fixed hypers per spec: focal γ=2, effective-number β=0.999 (n_c recomputed
from this model's labels — printed at start, record them), AdamW 1e-3, wd
0.01, cosine + 500 warmup, 25 epochs, batch 16, 10 held-out per dataset slice.
Outputs `routers.pt` + `report.json` (macro-F1, per-class F1/acc, per-layer
acc). Gate: eval macro-F1 should clearly beat the all-execute prior; if
`n_skip`/`n_repeat` are single digits the labels are degenerate — inspect the
label-gen improved fractions before evaluating.

## 5. Stage 4 — routed MMLU arm

Same bed, prompts and row schema as the direct arm
(`compare_programs.py --immediate --exact_match` on `data/mmlu_test.jsonl`,
980 items); bs=1, use_cache=False, decisions logged per row:

```bash
for w in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$w python scripts/baselines/drllm/eval_mmlu.py \
    --model_path $M --routers $OUT/drllm_routers/r1d7b/routers.pt \
    --problems data/mmlu_test.jsonl --out_dir $OUT/drllm_mmlu/r1d7b \
    --scaffold r1 --max_new_tokens 120 --temperature 0 \
    --shard_id $w --num_shards 8 > $OUT/drllm_mmlu/r1d7b/eval.s$w.log 2>&1 &
done; wait
```

- `--temperature 0` (greedy) is the primary, deterministic routed arm (the
  playbook rule). To pair against an existing sampled direct log, rerun with
  the direct arm's exact flags (`--temperature 0.6 --top_p 0.95
  --pred_confidence`) and the same `--k`.
- Resume-safe on (id, arm, sample) like compare_programs; rows carry
  `decisions` (realized per-layer 0/1/2) — report mean executed layers
  (`n_exec`) next to accuracy, that is the paper's efficiency axis.
- ~1–3 GPU-h per model (980 prompts x ≤120 cache-free tokens).

## 6. Verification checklist (per model, before the full run)

1. `python scripts/baselines/drllm/smoke_test.py` (CPU, no GPU/transformers):
   MCTS action semantics, label conversion, router shapes.
2. `python scripts/baselines/drllm/smoke_integration.py` (CPU, transformers):
   builds a tiny random Qwen2 and proves the driver is BIT-EXACT against the
   custom-path patch (forced counts == labels_to_path forward; routed pass ==
   frozen realized path; feature capture points). For a NEW family, also run
   the family's identity bit-exactness smoke (newmodels_gates.sh pattern).
3. Stage-1 smoke gate (above), then full launch.
