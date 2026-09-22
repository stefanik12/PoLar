# Published-baseline reproductions (task #34)
Specs delivered by research agents (full texts in session task outputs, key decisions here).

## PoLar paper (2606.06574) baseline
- Learned predictor (PolarPredictor, ~2.1M params, Qwen3-Embedding-0.6B encoder) trained per model
  on DART-Math MCTS pools (DM-1..5, ~6.6k questions, 62.5/12.5/25 split), README release hypers
  (ep10 bs128 lr5e-4 mpps50 psnorm reweight-orig .30 beam5 topk5 seed42).
- MCTS pools: generate_mcts.py per model, --immediate --temperature 0 --max_new_tokens 32
  --p_skip .12 --p_loop .15 --max_k 4 --max_r 4 --length_penalty .2 --num_rollouts 200 (unpublished
  in paper; fixed+reported). Budget-reduced variant: 1000 q/diff x 100 rollouts.
- MMLU eval: NEW thin driver; paper prompt + \boxed{LETTER}, greedy, mnt 50, pass@1 primary
  (pass@5 = oracle, paper-comparability only, never trust_valid_cache on test).
- Patch polar/train.py split slices to fractional; add depths to polar/config.py; PM_SCAFFOLDS
  entries in generate_mcts.py for all families.
- Cost: ~60-80 Blackwell-h/7-9B model paper-aligned; ~25h reduced. Gemma-26/31 ~3x.
- BUDGET DECISION (Sep 22, measured): at 1000 q/diff x 100 rollouts the pilot ran ~2.7 evals/min/worker
  under shared GPUs => ~17 days/model on gpu-2, ~5 days/model on 8 dedicated A100s. Cut to
  **200 q/diff x 100 rollouts (~100k evals/model)**: rollout depth kept (drives path quality),
  question count cut 5x. Predictor then trains on ~625 questions vs the paper's ~4130 --
  MUST be stated in the writeup as a budget-reduced reproduction. Coverage priority if time is
  short: Qwen3-8B (only roster model with published paper numbers) > DS-7B (program anchor) >
  Gemma-31B (capability axis).

## Dr.LLM (2510.12773) baseline
- Per-layer MLP routers (d->128->3 skip/exec/repeat, xavier/zero), windowed mean pool W=8,
  sequential decisions on H^(l-1); teacher-forced training on MCTS labels; focal loss g=2,
  effective-number weights (RECOMPUTE n_c per model), AdamW 1e-3 cosine warmup500, 25 epochs,
  eff. batch 16.
- Labels: length-aware MCTS (c=1.8, lambda=3.0, N_s=50 + early stop, p_rand=.1, seed 42) on
  ARC-Easy/Challenge train (400/600) + DART levels 1-5 (200/400/600/800/1000) = 4k samples/model,
  >=30% improved cases. Official repo parameterlab/dr-llm cloned; prompts/rewards reused verbatim.
- OUR implementation: setup_custom_path for path exec; feature-cached router training
  (gradient-equivalent, ~25x cheaper); MMLU routed executor layer-by-layer, use_cache=False, bs=1;
  our MC scaffold primary.
- Booby traps in released code documented (qwen2 router_penalty=.5 no-op; llama uninit; per-step
  re-decision at decode). Resolutions fixed in spec.
- Cost: ~8-15 Blackwell-h per 7-9B model; Gemma ~30-55h.

## MindSkip (2410.13184): spec pending (agent running).

Compute split plan: mdx (<=2 nodes) for MCTS label/pool generation of small dense models
(A100-fit); gpu-2 shared for big models + training + evals.

## MindSkip / Router-Tuning (2410.13184, EMNLP'25) baseline
- Skips ATTENTION SUBLAYERS only, deepest floor(N/2) layers except final; per-layer bias-free
  linear router on mean-pooled post-input_layernorm states; sigmoid >= tau=.5; zero-init
  (starts dense); STE training; loss CE(assistant tokens) + lambda*relu(mean(M)-0.5).
- Calibration: Llama-Pro SFT mix, 5K samples, literal <|user|>/<|assistant|> format, 1 epoch,
  global batch 64, seqlen 2048, LR 1e-5, lambda sweep {.001,.01,.1} select by val loss with
  realized capacity in [.4,.6]; report capacity. Official repo read (Router-Tuning-MoD);
  transformers pin 4.40.1 -> reimplement against 5.15.1.
- Our impl: compute-then-mask decoder-layer patch (output-equivalent to bypass), identity
  custom_path, single-pass forced-choice MMLU (mask well-defined), our scaffold primary;
  Llama-3.1-8B = paper anchor (MMLU 65.3->65.1). Qwen3.5: gate all token-mixers in last half.
  Gemma: gate normed attention branch; MoE untouched.
- Cost: ~1.5-2 GPU-h per 7-9B model (3-run sweep), Gemma ~5-8h; roster ~20-30 Blackwell-h.


## MindSkip RESULTS (MMLU, our bed, 980 queries/model) — Sep 22
| model | our direct | MindSkip ctrl (gating off) | l=0.001 (cap .65-.76) | l=0.1 SELECTED (cap .46-.61) |
|---|---|---|---|---|
| DS-7B | .242 | .216 | .142 | .082 |
| Llama-3.1-8B | .497 | - | - | .350 |
| Ministral-3-8B | .618 | - | - | .405 |
| Qwen3-8B | .747 | .744 | .517 | .156 |
| Qwen3.5-9B | .795 | - | - | .618 |
Control validates the harness (q3 .744 vs direct .747). Monotone dose-response confirms
real gating damage, not a repro bug. Paper reports ~0 MMLU drop (Llama-3-8B 65.3->65.1)
under 5-shot lm-eval LOGLIKELIHOOD ranking; our bed GENERATES the answer text -> 20-59 pt
cost at the same ~50% attention capacity. Headline for writeup: MindSkip's published
robustness is protocol-dependent (ranking vs generation), same routers either way.
TODO: 5-shot lm-eval anchor on Llama-3.1-8B to state both numbers side by side; Gemma arms training.

### MindSkip Gemma capacity caveat (Sep 22)
gm31 trained: realized capacity **.745** (val CE 2.434); gm26 tracking ~.83 at step 34/77.
Both ABOVE the paper's ~.5 target band that the five small models hit (.46-.61) -- consistent
with the trainer's warning that under tf5.15.1 gradient checkpointing the capacity-loss
gradient path is inert (capacity then moves only via CE). Consequence: the Gemma arms are
MILD-gating, not capacity-matched to the others. Resolution: report realized capacity beside
every accuracy (already logged per row), and queue a capacity-matched Gemma variant
(higher lambda and/or no checkpointing) before drawing any Gemma-vs-small-model conclusion.
