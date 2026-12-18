# Trained depth-routing baselines (Table 7, Table 1 baseline rows, Appendix D)

The three baselines were run in two configurations, using the same MMLU bed as our arms (980 test queries, the
model's own prompt scaffold, scored with `selection.ok`):

- **transfer**: the router is trained on the data its own paper used.
- **few-shot**: the router is trained on our 490 fit items, i.e. the 49 subjects x 10 demonstrations.

The code in this directory is a compact rewrite of what ran: `mindskip.py`, `drllm.py` and `polar_predictor.py`.
The PoLar predictor's release package (`polar/` and `run_polar.py`) is used unchanged. Arm names below are the
`dynroute/bank` names; `bank/SOURCES.json` gives the host directory each one was copied from. The scores are
recomputed by `python -m dynroute.tables.table7`.

Where things ran:

- `g2` means llmc-gpu-2, under `/data/llmc-michal/PP2/out`.
- `mdx` means `~/polar_out`.
- The few-shot driver is `scripts/mdx/fewshot_driver.sh` on g2. Its status log is `out/fs/status.txt`.
- Ad-hoc drivers that are not in the repository were saved in `~/claude_bkp/.claude/jobs/fddec760/tmp/`
  (Mac backup).

## MindSkip / Router-Tuning (`mindskip.py`)

**How it works.** Each of the deepest floor(N/2) layers (except the last) gets a bias-free, zero-initialised
linear router. The router reads the sequence mean of the pre-attention-normed layer input and gates that layer's
attention branch. On Gemma-4 the gated branch is the post-attention-normed attention output.

Training uses:

- loss: CE on assistant tokens + lambda * sum relu(capacity - .5), with a straight-through threshold;
- optimiser: AdamW lr 1e-5, cosine schedule with 3% warm-up, batch 1 x 64 accumulation, seqlen 2048;
- text format: the literal `<|user|>`/`<|assistant|>` encoding, not the chat template.

Evaluation:

- One cache-free prompt pass decides the mask, which is then frozen.
- Generation is cache-free, uses card sampling, and stops at 120 tokens.
- "Realized capacity" in Table 7 is the mean, over test queries, of the share of attention sub-layers left ON.

| arm | how it ran |
|---|---|
| `mskarm_{ds,lm8,min3,q3,q35}` | Training: mdx job 24134, `scripts/mdx/mindskip_sweep.sh`, lambda in {.001, .01, .1}, data = first 5,000 rows of the official Llama-Pro mix (`data/calib_mixed5000.jsonl`). 4,900 train rows and 100 validation rows (99 after filtering); 77 updates. Selection: `msk_select.py`. Evaluation: `scripts/mdx/mindskip_eval.sh`, which hard-codes the lambda=.1 routers; that is also what `select` picks. |
| `mskarm_{gm26,gm31}` | Training: g2 `gpu2_gemma_msk.sh`, **lambda=.1 only (no sweep)**, same data, 76 updates. Evaluation: same as above. gm26 was split into 2 shards (`gm26_arm_split.sh`). |
| `fs_mskarm_<m>` | `fewshot_driver.sh`: `fewshot_calibration` (490 rows, seed 233), `--epochs 10 --val_samples 50` (440 train rows, **69 updates**), lambda swept and selected inline, then evaluated. gm31: two writers collided and `consolidate_fs.sh` kept the first row per id. gm26: the arm has 0 rows; its selected lambda (.001) was never evaluated ("–" in the table). |

Departures from Appendix D:

- **Gradient checkpointing on every transfer router, small models included.** Both mdx and the Gemma runs passed
  `--gradient_checkpointing`. Under transformers 5.15.1 the capacity term is then computed in a no-grad first
  forward. Even so, the small models reached capacity .42–.65 at lambda=.1. So "checkpointing inerts the loss at
  Gemma scale" does not single out the Gemmas.
- **The selection rule has an unstated fallback.** If no lambda lands in [.4, .6], the run closest to .5 is taken.
  This happened for:
  - DeepSeek transfer (validation capacity .653);
  - Qwen3.5 few-shot (.618);
  - Gemma-31B few-shot (.855);
  - Gemma-26B few-shot (.601).
- **The few-shot Gemma arm is not capacity-matched.** gm31 few-shot has test capacity .856, while Appendix D says
  the few-shot arms are capacity-matched.
- **Selection uses a different capacity from the one reported.** It uses the training-time validation capacity
  (99 or 50 calibration rows); Table 7 reports the test-time capacity.
- **DeepSeek few-shot**: lambda .001 and .01 are identical runs. Validation capacity is below .5, so the relu
  capacity term is 0.

## Dr.LLM (`drllm.py`), few-shot only in Table 7

**How it works.** Each layer has an MLP router (d -> 128 -> 3) over 8 window means of that layer's input. Logits
are averaged over the windows and the arg-max decides skip / execute / repeat. Decisions are sequential across
layers.

| arm | how it ran |
|---|---|
| `fs_drllmarm_<m>` | **Labels** (`fewshot_labels`): for each fit item, the shortest valid program among the subject's top-10, using teacher-forced greedy-match evidence. Items with no valid program are dropped. Kept items: ds 267, lm8 299, min3 358, q3 428, q35 440, gm26 391, gm31 431; both Gemmas are all-execute. **Features**: teacher-forced, prompt-token windows. **Training**: 25 epochs, batch 16, lr 1e-3, 500 warm-up steps, focal gamma 2, beta .999, first 10 samples held out. **Evaluation**: one routed decision pass, then the program is frozen; greedy, 120 tokens, cache-free. gm26 was finished by `gm26_clean_restart.sh` (2 shards, resumed). gm31 was deduplicated by id. |

Departures and properties of the run:

- **The test arm is greedy.** The driver passed no sampling flags, while Direct is card-sampled.
- **Features at train time and test time come from different prompts.**
  - Training (label) prompts: chat template + the reasoning-closing prefill only. No system prompt, no answer
    scaffold. Ministral gets `[THINK][/THINK]`.
  - Test decision pass: the full immediate-mode prompt, i.e. the system prompt + `The final answer is \boxed{`.
- **Warm-up never finishes for some models.** 257–430 training samples give 425–675 steps, so DeepSeek, Llama
  and Ministral never leave the 500-step warm-up.
- **Gemma routers only execute.** Their labels contain only "execute" (class counts [0, n, 0]), so both Gemma
  arms are the greedy standard pass.
- **Transfer labels exist but were never trained on.** Labels from ARC-E/C and DART 1–5 (`scripts/baselines/drllm/label_gen.py`)
  are complete for DeepSeek only: 3,504 rows, DART-5 504/1000. Other models are partial. The routed transfer arm
  was never run.
- **The paper's gm26 cell (.789\*) is a 21-row snapshot.** It is fs_final.py at 09-23 19:05, covering 2 subjects.
  The completed arm in the bank scores .848.

## PoLar predictor (`polar_predictor.py`)

The release predictor (Qwen3-Embedding-0.6B encoder + head) is trained with `run_polar.py`: 10 epochs, batch 128,
lr 5e-4, seed 42, 50 paths per sample, fractional 62.5/12.5/25 train/val/test slices. It decodes 5 candidates
(threshold .5, max_pack 4, beam 5, top_k_ops 5). Each candidate is executed greedily with 50 tokens on the
immediate-mode prompt, and Table 7 reports rank 1.

| arm | how it ran |
|---|---|
| `polararm_{ds,lm8}` | **Pools** (`transfer_pool`): mdx `scripts/mdx/polar_pools_mdx.sh`, i.e. generate_mcts.py with 100 rollouts, reward = correct − .2·len/D, greedy 32 tokens, **200 questions per DART level** (paper: ~4,100 questions in total). **Training**: `polar_merge_train.sh` with `--eval_all_diffs` (625 training questions). **Evaluation**: `scripts/mdx/polar_mmlu_arms.sh`. **The lm8 run had no system prompt.** |
| `fs_polararm_<m>` | **Data** (`fewshot_samples`): valid = top-10 programs with greedy match, invalid = the rest, seed-233 shuffle. **Training**: `--target_diff 1`, on 62.5% of the kept items (166–275). **Evaluation**: `fewshot_driver.sh`, with system prompts for lm8 and min3. gm26 was evaluated with `--top_k_paths 1` (`gm26_top1.sh`, then `gm26_clean_restart.sh`), so it has no pass@5. |

Departures and properties of the run:

- **The release flags were not used.** `--per_sample_weight_normalize --reweight_original_path_if_shorter_valid
  --original_path_weight 0.30` were not passed, in either configuration.
- **The rank-1 program is always the standard pass.** This holds on 980/980 queries for every model and both
  configurations. Every PoLar cell is therefore the greedy 50-token standard pass.
- **The transfer lm8 vs few-shot lm8 gap (.383 vs .501) is entirely the missing system prompt.** Both arms run
  the standard pass.
- **The transfer pools are lost.** mdx `/data/IKOU/experiments/0371_aimo` was emptied. Only the merge/train logs
  and the checkpoints remain.
- **The paper's gm26 few-shot cell (.850\*) is a snapshot.** It is 480 of 980 queries of an earlier top-1 run,
  computed as a micro average. The completed arm in the bank scores .846.

## Checks (`dynroute/checks/`, run on llmc-gpu-2 CPU)

- `check_baselines_data.py` covers:
  - lambda selection = the evaluated lambdas (5 transfer + 7 few-shot);
  - the few-shot calibration set = stored;
  - `encode` = the original;
  - Dr.LLM labels = the stored `labels.mmlu_fewshot.<m>.jsonl` (7 models);
  - the PoLar few-shot corpus = the stored `merged_mcts_samples.json` (7 models);
  - pool bookkeeping = the stored DeepSeek DART pool on g2.
- `check_baselines_models.py` compares against `llm_depth_router` on 8-layer truncated real checkpoints of all
  7 models (float32). Everything is bit-equal, with one exception: Gemma-26B MoE router gradients agree only to
  3e-6 relative, because its CPU backward is not bit-deterministic even run-to-run with the same code.
  - MindSkip: eval logits, masks, training loss and gradients, the frozen-mask arm, and the routers.pt format;
  - Dr.LLM: forced features, routed decisions, the routed greedy arm, and the label prompts.
  - It also checks:
    - the MindSkip training loop vs `train_mindskip.py`, with and without checkpointing;
    - Dr.LLM router training vs `train_router.py` on synthetic features;
    - PoLar decoding with the stored few-shot checkpoints vs the stored candidate rows.
- Not checkable: transfer-pool generation itself (the pools are lost; the MCTS is `search.MCTS`, checked in
  `check_search.py`).
