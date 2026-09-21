# PoLar-paper baseline (arxiv 2606.06574) — launch plan

Reproduction of the paper's learned-predictor baseline on our roster + MMLU bed
(see `docs/baselines/README.md`, PoLar section). Order: **pools → predictor
training → MMLU eval**. All commands assume repo root, `PYTHONPATH=$PWD`.

## 0. Roster

| tag  | model_path                               | depth | scaffold          | host  | notes |
|------|------------------------------------------|-------|-------------------|-------|-------|
| lm8  | meta-llama/Llama-3.1-8B-Instruct         | 32    | `plain` + SYS     | mdx   | SYS = verbatim-option system prompt (below) |
| min3 | mistralai/Ministral-3-8B-Reasoning-2512  | 34    | `ministral3_sys` + SYS | mdx | text stack = Ministral3Model |
| q35  | Qwen/Qwen3.5-9B                          | 32    | `qwen3_5`         | mdx   | |
| ol3  | allenai/Olmo-3-7B-Instruct               | 32    | `plain`           | mdx   | |
| apt  | swiss-ai/Apertus-8B-Instruct-2509        | 32    | `plain`           | mdx   | |
| sm3  | HuggingFaceTB/SmolLM3-3B                 | 36    | `smollm3`         | mdx   | |
| gm26 | google/gemma-4-26B-A4B-it                | 30    | `gemma4`          | gpu-2 | MoE; 1 GPU/worker on Blackwell |
| gm31 | google/gemma-4-31B-it                    | 60    | `gemma4`          | gpu-2 | `POLAR_DEVICE_MAP=auto`, 2 GPUs/worker on A100 (1 on Blackwell) |

`SYS="Answer with the exact text of the correct answer option, copied verbatim. Never answer with just the option letter and never paraphrase the option."`
(canonical for lm8, `scripts/mdx/lm8_llmc.sh`; min3's direct arm also ran with a system prompt — reuse the same SYS.)

Environments: mdx = `~/polar-venvs/tf5mdx` inside the apptainer wrapper
(`scripts/mdx/wrap_generate_mcts.sh` pattern; compute nodes are OFFLINE →
prefetch weights to HF cache, run with `HF_HUB_OFFLINE=1`). gpu-2 =
`/data/llmc-michal/PP2/venv-tf5`. Check foreign `out_dir`s before claiming
GPUs on gpu-2 (a second agent shares the account).

## 1. Data prep (once, any host with bandwidth)

```bash
# streams ~5 GB of parquet once; writes {data_root}/{model}/dart-math-diff-N/problems.jsonl
python scripts/baselines/polar_data_prep.py --data_root ./data
# quick sanity without the download:
python scripts/baselines/polar_data_prep.py --rows_api_limit 300 --no_emit
```

Target counts default to the paper's 565/1349/1579/1537/1577; the script
reports achieved-vs-paper per level. rsync `./data/` to mdx/gpu-2 afterwards.

## 2. Reduced-variant MCTS pools (1000 q/diff x 100 rollouts)

Fixed search/reward config (docs/baselines/README.md): `--immediate
--temperature 0 --max_new_tokens 32 --num_rollouts 100 --p_skip 0.12
--p_loop 0.15 --max_k 4 --max_r 4 --length_penalty 0.2 --limit 1000`
(the problem files are pre-shuffled seeded, so `--limit 1000` is a fixed random
1000-question subset; paper-aligned variant later: drop `--limit`, `--num_rollouts 200`).

Per (model, diff), 1 shard per GPU, resume-safe. mdx worker loop (8x A100/node,
one node per model; put it inside the sbatch/apptainer wrapper):

```bash
M="Qwen/Qwen3.5-9B"; SC="qwen3_5"; DATA=./data; NSH=8
for d in 1 2 3 4 5; do
  for w in $(seq 0 $((NSH-1))); do
    CUDA_VISIBLE_DEVICES=$w HF_HUB_OFFLINE=1 python generate_mcts.py \
      --model_path "$M" --scaffold $SC \
      --problems $DATA/$M/dart-math-diff-$d/problems.jsonl \
      --data_root $DATA --target_diff $d --limit 1000 \
      --num_rollouts 100 --temperature 0 --immediate --max_new_tokens 32 \
      --p_skip 0.12 --p_loop 0.15 --max_k 4 --max_r 4 --length_penalty 0.2 \
      --seed 42 --shard_id $w --num_shards $NSH \
      > $DATA/$M/dart-math-diff-$d/s$w.log 2>&1 &
  done
  wait
  python generate_mcts.py --model_path "$M" --data_root $DATA --target_diff $d --merge
done
```

Repeat with the per-model `M`/`SC` from the roster table (lm8/min3: no
`--system_prompt` flag exists in generate_mcts.py — the immediate prefill is the
scaffold; their SYS prompt matters only at MMLU eval time). gpu-2 (Gemma): same
loop with `GPUS=(1 2 3 4 5 6 7)`-style explicit GPU picks and, for gm31 on
A100-class cards, GPU pairs (`CUDA_VISIBLE_DEVICES=0,1 ...
POLAR_DEVICE_MAP=auto`, `NSH=4`).

Cost guide (docs/baselines/README.md): ~25 GPU-h per 7–9B model for the reduced
variant; Gemma ~3x. Guards to trust: unknown `--scaffold` now RAISES (no silent
r1-prefill fallback), and non-identity paths run cache-free under transformers 5.x.

Sanity gate per model before training: `initial_score` mean over diff-1 should
be well above 0 (the model can do easy DART math under the immediate scaffold at
all), and every diff dir has `merged_mcts_samples.json` with 1000 samples.

## 3. Predictor training (release hypers, union of diffs)

Fractional 62.5/12.5/25 splits are now the default (`--legacy_slices` restores
the release's absolute 0:1250/1250:1500/1500:2000). **Use a per-model
`--save_dir`**: checkpoint filenames only embed the model id for Qwen models
(`_qwen_model_suffix_for_naming`), so a shared save_dir would collide.

```bash
M="Qwen/Qwen3.5-9B"; TAG=q35
python run_polar.py --model_path "$M" --data_root ./data \
  --save_dir outputs/polar_baseline/$TAG \
  --eval_all_diffs \
  --num_epochs 10 --batch_size 128 --learning_rate 5e-4 --seed 42 \
  --max_paths_per_sample 50 --per_sample_weight_normalize \
  --reweight_original_path_if_shorter_valid --original_path_weight 0.30 \
  --beam_size 5 --top_k_ops 5 --top_k_paths 5 \
  --max_new_tokens 50
```

Notes:
- needs GPU + `Qwen/Qwen3-Embedding-0.6B` in the HF cache (prefetch on mdx);
- training prints `Saved checkpoint: ...` — capture that path for step 4;
- run_polar.py then runs the DART-side eval on the held-out 25% (pool-internal
  sanity only; it trusts the MCTS valid cache by default and is NOT a reported
  number — the reported eval is step 4, which never uses any cache).

## 4. MMLU eval (the reported baseline number)

980 questions (`data/mmlu_test.jsonl`, 49 subjects x 20, golds = option texts).
Decode: threshold .5, max_pack 4, beam 5, top_k_ops 5, top-5 candidate paths.
Execution: greedy, `--max_new_tokens 50`, direct boxed prompt, family scaffold;
scoring via the bed's `qn()` normalization. pass@1 = primary; pass@5 = oracle.

```bash
M="Qwen/Qwen3.5-9B"; TAG=q35; SC="qwen3_5"; CKPT=outputs/polar_baseline/$TAG/polar/all_diffs/<from step 3>.pt
O=out/polar_mmlu_$TAG; NW=8
for w in $(seq 0 $((NW-1))); do
  CUDA_VISIBLE_DEVICES=$w python scripts/baselines/polar_eval_mmlu.py \
    --model_path "$M" --checkpoint_path $CKPT --scaffold $SC \
    --problems data/mmlu_test.jsonl --out_dir $O \
    --max_new_tokens 50 --shard_id $w --num_shards $NW > $O/s$w.log 2>&1 &
done
wait
python scripts/baselines/polar_eval_mmlu.py --summarize --out_dir $O
```

lm8/min3 additionally pass `--system_prompt "$SYS"`. gm31 on A100s: GPU pairs +
`POLAR_DEVICE_MAP=auto` as in step 2. Cost: <=5 candidate generations x 50
tokens per question — minutes-to-an-hour per model, not a bottleneck.

## 5. Bookkeeping

- Everything is resume-safe: generate_mcts checkpoints per-rollout under
  `ckpt/`, the eval driver skips finished (id, arm, sample) rows.
- Never pass `--trust_valid_cache` reasoning anywhere near MMLU: the driver has
  no such flag by construction.
- Archive per model: 5x `merged_mcts_samples.json`, the checkpoint `.pt`, the
  `results.shard*.jsonl` of the MMLU run, and the `--summarize` output.
