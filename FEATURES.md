# Dynamics-feature documentation (program scorers)

Features used by the edit/program scorers (`feature_analysis.py`, `listwise_scorer.py`,
`run_scorer_pipeline.py`, `train_edit_scorer.py`, `train_scorer_282.py`). All are computed
from **prefill-only forwards** (no generation, no ground truth) on the immediate-mode
prompt (chat template + "Give the final answer directly." + `</think>…\boxed{` scaffold).

## Measurement setup

- Forward hooks on every decoder layer capture, after each **executed step** of a
  program, the hidden state at the **last prompt token position**. A looped layer
  yields one state per pass.
- `p_states[0..L-1]` = candidate program's trajectory (L = executed length);
  `f_states[0..27]` = the full path's trajectory, computed once per problem and cached.
- `hp` / `hf` = final states of the program / full run.
- **Logit-lens** distribution of a state `h`: `softmax(lm_head(final_norm(h)))` over the
  vocabulary — the model's own output head applied to an intermediate state.
  `p_probs` / `f_probs` = logit-lens of `hp` / `hf`.
- `D = 28` original layers.

## Dynamics scalars (11)

| # | name | definition | intuition / finding it encodes |
|---|------|------------|-------------------------------|
| 0 | `displacement` | `‖hp − hf‖ / ‖hf‖` | how far the edit moved the final state |
| 1 | `norm_ratio` | `‖hp‖ / ‖hf‖` | in-distribution health; blow-up/collapse detector |
| 2 | `kl` | `KL(p_probs ‖ f_probs)` | output-distribution shift vs the full model ("KL proximity"); dominant discriminative feature |
| 3 | `entropy` | `−Σ p log p` of `p_probs` | commitment of the program's one-step answer |
| 4 | `top1_agree` | `argmax p_probs == argmax f_probs` (0/1) | would the one-step answer change at all |
| 5 | `confidence` | `max(p_probs)` | peak probability of the program's answer |
| 6 | `contract_mean` | mean over repeated layers ℓ of `d2/d1`, where `d1`/`d2` = state change of the 1st/2nd application of ℓ (default 1.0 if no loops) | loop convergence: <1 contractive (helpful loops), >1 expansive (harmful) |
| 7 | `contract_max` | max of the same ratios (default 1.0) | worst-case loop expansion |
| 8 | `contrib_mean` | mean over skipped layers ℓ of `‖f_states[ℓ] − f_states[ℓ−1]‖ / ‖f_states[ℓ−1]‖`, measured **in the full run** (default 0.0 if no skips) | how much computation the skip removes |
| 9 | `contrib_max` | max of the same (default 0.0) | largest removed contribution (amputation detector) |
| 10 | `spikiness` | `max(Δ)/mean(Δ)` over program per-step deltas `Δi = ‖p_states[i+1] − p_states[i]‖` | single-step instability |

## Program-shape features (6)

| # | name | definition |
|---|------|------------|
| 11 | `exec_frac` | executed length / D |
| 12 | `distinct_frac` | distinct layers executed / D |
| 13 | `skip_frac` | skipped layers / D |
| 14 | `rep_frac` | repeated layers / D |
| 15 | `skip_pos` | mean skipped-layer index / D (0.5 if none) |
| 16 | `rep_pos` | mean repeated-layer index / D (0.5 if none) |

## Layer-diff depth profile (7 + 7)

Per kept layer `i`: relative trajectory divergence
`d(i) = ‖p_states[last exec of i] − f_states[i]‖ / ‖f_states[i]‖` (last-token states,
aligned by original layer index). Averaged into 7 bins of 4 consecutive layers:

| # | name | layers |
|---|------|--------|
| 17–23 | `profile_bin0..6` | 0–3, 4–7, 8–11, 12–15, 16–19, 20–23, 24–27 |
| 24–30 | `coverage_bin0..6` | fraction of each bin's layers the program executes (disambiguates "no divergence" from "not measured") |

Learned weights show a signed depth pattern: divergence in early bins (0–2) and the final
bin (6) predicts failure; divergence in late-middle bins (4–5) predicts success.

## Gate features (two-level pipeline only, full run only; 9)

Answer entropy and confidence of `f_probs`; `‖hf‖`; mean / max / spikiness of full-run
per-step deltas; mean step size in the early / middle / late thirds of depth.

## Known caveats

- Features are heavily **redundant** (ablating any family costs ≤0.002 AUC); `kl` +
  profile bins carry most unique signal; `displacement` is fully absorbed by them.
- `contract_*` are **gated** on the program actually looping (default 1.0 otherwise),
  which dilutes them in pooled fits despite strong within-loop discriminativity.
- `contract_*` aggregate **per repeated LAYER**, not per repeated block: for each layer
  with ≥2 executions, ratio = (state change at its 2nd execution)/(state change at its
  1st). For adjacent repeats (`…, i, i, …`) this is exact self-composition; for
  block-wise loops (`[0..4, 0..4]`) the two executions are separated by the rest of the
  block, so the ratio approximates block-level contraction. The dynamics probes measured
  the cleaner per-block boundary-aligned ratio; a per-block feature would be more
  faithful and is a known possible improvement.
- Linear models are at this feature set's ceiling (~0.80 AUC); an MLP overfits and is
  worse. See `~/polar_out/feature_analysis.json` for weights/ablations.
