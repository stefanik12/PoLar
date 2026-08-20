# Textual ARC-AGI: depth reallocation results

Model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (28 layers). All numbers use the
multiple-choice textual ARC set built by `prep_arc.py`, scored with **k-ordering
consistency**: a program is correct on a problem only if it picks the gold option under
all 3 stored option orderings (gold in a different slot each). Uniform guessing therefore
passes at (1/4)^3 = 1.6%, and a constant-letter program at exactly 0%.

## 1. Data construction

`InternLM/ARC-VL` (arXiv 2511.15703) turned out to contain **no data-construction
pipeline** — it is an inference-time prompting method whose whole data layer is 78 lines
that `listdir` the `fchollet/ARC-AGI` task JSONs, take `data["test"][0]` only, and render
grids as bare Python `str()` of a nested list. It scores with a gpt-4o-mini judge. What
was reproduced from it: the loader protocol, the Appendix-A prompt wording, the colour
legend, and the `str()` encoding. The multiple-choice layer and everything below is new.

| file | items | note |
|---|---|---|
| `data/arc1-train-mc.jsonl` | 262 of 400 tasks | 3 demos + query; `--max_cells 200` filter |
| `data/arc1-eval-mc.jsonl` | 177 of 400 tasks | held-out split, never used for tuning |
| `data/arc1-oneshot-{train,eval}.jsonl` | 259 × 4 roles | one-shot: `fitA fitB testA testB` |
| `data/arc1-{train,eval}-mc-t.jsonl` | 260 / 176 | `--tight_distractors` (harder) |

Verification: 1317/1317 variants round-trip to the original ARC gold, gold unique in every
item, 0 defects. An independent blind check solved 20 sampled items **20/20 correct**, 0
ambiguous / wrong-gold / trivial / unsolvable. It flagged that ~25% of items had one
out-of-palette distractor (a free elimination); `--tight_distractors` removes all 92 such
distractors and costs only 2-4 accuracy points, so the v1 numbers stand.

## 2. Base model

| | train (262) | eval (177) |
|---|---|---|
| single 4-way choice | .626 | .655 |
| 2 orderings consistent | .450 | .401 |
| **3 orderings consistent** | **.309** | **.271** |

Same regime as this model's GSM8K direct accuracy (24-30%), deliberately.

Forced choice costs **one forward pass, no decoding** (`arc_mc.choose_letter`: argmax over
the option-letter token ids after the `\boxed{` prefill; A-D are single tokens 32-35).
That is what makes 150-rollout MCTS over 262 problems take 47 minutes.

## 3. MCTS program discovery — and why raw labels must be verified

`generate_mcts.py --task arc_mc`, 150 rollouts, `p_skip .12 / p_loop .08 / max_r 2 / λ .2`.

| | raw MCTS labels | **verified** |
|---|---|---|
| full-depth correct | .309 | .309 |
| full-depth misses repaired | .453 (82/181) | **.210 (38/181)** |
| oracle | .622 | .454 |

**On a 4-way MC task, 150 rollouts against a fixed set of orderings is a
multiple-comparisons trap.** Re-scoring all 333 discovered programs on 3 **held-out**
orderings: survival **119/333 = .357** for "valid" programs vs **7/524 = .013** for
MCTS-rejected ones (matching the .0156 uniform prediction, so the control is calibrated).
Real effect at 27× the null, but ~2/3 of raw labels were luck. What pointed here first was
overdispersion: valid-programs-per-missed-problem had 52% zeros with a tail to 12, which
independent per-program guessing cannot produce.

Replicating GSM8K: verified repairs are 25 loop + 31 mix, **zero pure-skip**; programs are
near-unique per problem (653/657); loop-early / skip-late motif holds.

## 4. Loop motifs — real, but on the safety axis not the repair axis

All contrasts against the **MCTS-evaluated-but-invalid** programs on the same problems
(identical proposal distribution, opposite outcome); CIs from a bootstrap over problems.

| motif | valid | invalid null | diff (95% CI) |
|---|---|---|---|
| loop **L1-L2** | .821 | .618 | +.203 [+.122, +.279] |
| loop **L11-L18** | .306 | .148 | +.158 [+.080, +.243] |
| avoid **L5-L6** | .134 | .253 | −.119 [−.187, −.054] |
| **never loop L26-L27** | .027 | .137 | −.111 [−.137, −.077] |
| **two passes, not three** | .672 | .526 | +.146 [+.093, +.196] |
| cross-problem Jaccard | .283 | .211 | +.086 [+.046, +.142] |

Bonferroni survivors over 28 layers: L1, L14-L17 enriched; L27 depleted (0/56 programs ever
loop the last layer). Block **size** is irrelevant. Cross-problem agreement (.283) is
barely below within-problem (.336) → the motif is model-level, not problem-level.

**But splitting survivors into repairing (n=56) vs merely preserving (n=63), every contrast
is null** (L11-18 +.092 CI [−.006,+.193]; L1-L2 +.004; two-pass .672 vs .721). So the
structure sits on the valid-vs-invalid axis, not the repair axis — the same dichotomy as
the loop-geometry verdict and the "contraction predicts safety, not correctness" result,
reached independently and structurally rather than geometrically.

## 5. The main result: a FIXED program nearly doubles accuracy

Unlike the math domain, where no fixed route ever beat full depth.

| route | 3-demo train | held-out orderings | **unseen eval split (177)** |
|---|---|---|---|
| full depth | .309 | .336 | **.271** |
| **M027** = loop L15-18 ×2 | **.500** | .469 | .446 |
| **M047** = loop L1-2 + L16-17 | .477 | .466 | .418 |
| **A020** = loop L1-4 + L16-17, skip L23 | .462 | .485 | **.475** |
| A029 | .378 | .447 | .424 |
| A003 | .385 | .401 | .367 |

All five beat full depth on every axis. Routes were selected on the one-shot data, so the
3-demo and eval-split columns are held out. **M047 was hand-designed from the §4 motif
analysis** and matches the MCTS-discovered routes — the layer statistics were predictive
enough to construct a working program directly.

One-shot cross-fitted best-single-route: **.392, 95% CI [.337, .446]** vs full depth .221.

## 6. Per-problem selection: heterogeneity is real, exploiting it is not

### Existence (strict: correct on all 6 orderings, luck per program = 0.024%)

| | reliably solves | luck floor |
|---|---|---|
| full depth | .116 | .0002 |
| M047 (best constant) | .264 | .0002 |
| **any of 95 programs** | **.605** | .0229 |

**Existence headroom +.341.** 156 problems the constant misses are reliably solved by some
program, with a mean of **7.5 of 95** programs working — roughly 1 in 12, not a needle.
39% of problems (181/458) have no reliable program at all.

The .78 oracle quoted earlier was **hindsight, not headroom**: cross-fitted (choose the
program on ordering set 1, score on set 2) gives **.417**, and the best fixed program
already gets .415. It is *not* a luck artifact — the oracle-vs-pool-size curve does not fit
`1−(63/64)^k` at all (at k=1: measured .204 vs formula .016) — the two curves merely cross
near k=95. But the oracle saturates (48 → 95 programs buys 5 points), and if programs
succeeded independently 24 would already cover 100% (they cover 66%), so they are largely
redundant: they solve the *same* problems.

Which programs suit a problem **is** a repeatable property: per-item overlap between
ordering sets .370 vs .147 null, difference +.223 [+.189, +.257].

### Best per-problem configuration that needs NO validation set

**Recipe:** score each candidate program by the mean forced-choice probability it assigns to
the correct option on **the task's own two demonstrations**, and take the argmax. One number
per program, from the examples that ship with the puzzle. No validation set, no cross-task
prior, no tuned hyper-parameter.

| policy (same 229 tasks, held-out orderings) | acc |
|---|---|
| full depth | .225 |
| **per-problem, own 2 demos only** | **.384** |
| best fixed program (validation-set prior) | .402 |
| best fixed program, cross-fitted on test labels | .392 |

| paired comparison | better / worse | net | p |
|---|---|---|---|
| per-problem vs best fixed program | 29 / 37 | −8 | **0.39** |
| per-problem vs full depth | 75 / 17 | +58 | 7e-10 |
| best fixed vs full depth | 77 / 12 | +65 | 9e-13 |

So per-problem selection from two examples **matches the best fixed program (p = .39)** while
using no validation data at all, and beats full depth by 16 points.

Two things make it work. **The score must be continuous:** `P(gold)` .384 ≈ mean margin .382
> worst-ordering margin .343, while pass/fail counting collapses to .321 because it ties ~20
programs at the top; `P(gold)` has a unique argmax on every task. And **combining features
does not help** (z-sums .373-.380), so the recipe stays simple.

**It is genuinely per-problem, not the constant in disguise:** it agrees with the constant on
only 26/229 tasks (11%) and spans 37 distinct programs (A003 ×50, A002 ×31, M047 ×26, M030
×25). Contrast the "fits either demo + best-prior" policy below, which also lands near the
constant (.391) but gets there by *picking the constant on 67% of tasks*.

This refines the deflation story in the next subsection: "per-task profiling costs accuracy"
holds for hard pass/fail filters combined with a global prior, but **not** for the continuous
per-problem score, which reaches parity with zero validation data. The earlier failure was
the selector discarding the continuous signal, not a property of per-problem selection.

### The missing cell: per-problem selection in the 3-DEMO format (unseen eval split)

Fixed routes were measured in the 3-demo format but per-problem selection had only been
run one-shot. `prep_arc_fitdemos.py` builds leave-one-demo-out fit items for the 177
eval tasks (context = all other demos, so fit prompts match the test format) with **8
option orderings per demo** instead of 3; selection = argmax mean P(gold) over ~3.4
demos x 8 orderings; scored on the same test orderings as A020's .475.

| policy (177 unseen tasks, k=3) | acc |
|---|---|
| full depth | .271 |
| **per-problem, own demos, argmax P(gold)** | **.429** |
| best fixed, cross-fitted | .443 |
| A020 (in-sample best fixed) | .475 |

Paired: vs full depth better 34 / worse 6 (p=8e-6); vs A020 better 14 / worse 22
(p=0.24, indistinguishable). 23 distinct routes chosen (top: M030 = loop L16-18 x2,
the mid-band motif) — genuinely per-problem.

**More trials saturate.** Selection accuracy vs evidence size (subsampled from the
recorded per-ordering values):

| | 1 ord | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| 1 demo | .316 | .316 | .395 | .395 | .412 | .424 |
| 2 demos | .328 | .339 | .424 | .384 | .424 | .429 |
| all demos | .333 | .395 | .412 | .424 | .429 | .429 |

1→3 orderings buys +.08-.10; beyond ~6 total measurements the curve is flat, and the
old 2-demos-x-3-orderings budget already sat at saturation (.424 vs .429, paired
p=1.0). **The gap to the oracle is therefore a signal-validity ceiling, not estimation
noise**: the demos are now measured essentially perfectly, and what limits selection is
that what they measure differs from what the test needs. Further gains require a
different evidence channel (e.g. label-free behaviour of the path on the test input),
not more demo trials.

### Selection from the two demonstrations only

The demos do carry per-problem signal — after removing route quality *and* problem
difficulty, residual test-pass rate goes −.036 → +.017 → +.058 across 0/2 → 1/2 → 2/2 demo
passes (contrast +.094, z = +14.2).

Three defects were discarding it: `score_variants` computed the per-letter logits and
**threw them away** (2 bits to rank ~100 candidates → ties in blocks of ~9, so the
tie-break became the policy); it **short-circuited** on the first miss (2-of-3 recorded as
0-of-3); and the policy **hard-filtered** then ranked by prior, abstaining on 41% of tasks.
`--full_evidence` now records the forced-choice probability and margin per ordering.

| selector (demo labels only, scored on held-out orderings) | acc |
|---|---|
| full depth | .228 |
| constant program | .402 |
| pass/fail evidence, 2 bits [old] | .422 |
| **worst-ordering margin** | **.433** |
| mean margin | .397 |
| per-ordering pass count 0..6 | .405 |
| **fully nested (feature AND λ chosen on training folds)** | **.423** |
| existence bound | .605 |

Nested selector beats the constant by +2.1 points (better on 35 tasks, worse on 24, net
+11, sign-test **p = .096**) — a trend, closing ~10% of the gap to the existence bound.
**Worst-ordering margin wins in 187/200 folds**: what predicts transfer is a program's
worst-case confidence across orderings, i.e. robustness, not average correctness.

Why the constant is so hard to beat: **Spearman(route's demo-fit rate, route's test
accuracy) = .971** across the 95 programs. The demos are a near-perfect thermometer for
*global* program quality and say little about *this* problem — the within-problem effect
(+.094) is small next to the route-quality spread (0 to .41). The task-agnostic prior
resolves to exactly one program (M047) for all 258 tasks.

## 7. Chain-of-thought context: reasoning does not help, and past ~1024 tokens it hurts

**COMPLETE** — all three budget sweeps finished on all 60 items, so no prefix-matching
caveat applies. Same items, same k=3 consistency rule, so every number is comparable.

`--arc_cot` reasons, then extracts the letter from the last `\boxed{}` (accepting a grid and
matching it to the options, since the model often answers with the matrix). If reasoning
never commits, **budget forcing** closes `</think>`, appends the answer scaffold to the
already-generated tokens, and takes a forced choice.

### Thinking-budget sweep (60 items, 3-demo train set)

| thinking budget | full depth | M027 (loop L15-18) | M047 (loop L1-2,L16-17) |
|---|---|---|---|
| 0 tokens (1 forward pass) | .317 | .433 | .433 |
| 256 tokens | **.350** | **.467** | .400 |
| 1024 tokens | .300 | .400 | .367 |
| 4096 tokens | .200 | .333 | .233 |

Per-ordering accuracy (same data, 3× the sample size):

| thinking budget | full depth | M027 | M047 |
|---|---|---|---|
| 256 | .678 | .739 | .672 |
| 1024 | .600 | .717 | .672 |
| 4096 | .517 | .678 | .556 |

16k arm (partial by design — these jobs cannot finish their work list; see cost note):
train `full .069 / M027 .074 / M047 .037` (n≈28 each), eval `full .074 / M027 .071 /
M047 .000` (n≈27). Per-ordering .29-.44.

### What this establishes

**The model never finishes reasoning at any budget.** `hit_cap` is 100% and budget forcing
fires on 92-100% of generations, up to a mean of 14,274 tokens at the 16k cap. So the sweep
measures *unfinished reasoning followed by a forced answer* — there is no budget at which
this model completes a chain of thought on a grid task.

1. **Reasoning buys nothing.** 0 → 256 → 1024 tokens moves full depth .317 → .350 → .300
   and M027 .433 → .467 → .400: flat within noise (SE ≈ 6 points at n=60). Spending 1024
   tokens of generation lands where one forward pass does.
2. **Past ~1024 tokens it actively harms**, monotonically in the per-ordering measure:
   full depth .678 → .600 → .517, M047 .672 → .672 → .556. By 16k every route is at
   .00-.07 on the k=3 rule. Longer unfinished reasoning degrades the forced readout.
3. **Depth reallocation is the effective intervention and is orthogonal to reasoning.**
   Both programs sit above full depth at *every* budget (0: +12/+12, 256: +12/+5,
   1024: +10/+7, 4096: +13/+3). The gain neither grows nor washes out with thinking time.
4. **M027 is uniquely robust to it** — the unpredicted result. It holds .433 → .467 → .400
   → .333 across the whole range and its per-ordering accuracy barely moves (.739 → .717 →
   .678) where full depth loses 16 points. **At 4096 tokens M027 still beats full depth's
   zero-token score (.333 vs .317)**, i.e. one forward pass through a looped-L15-18 program
   plus 4096 wasted tokens still outperforms the unmodified model thinking not at all.
   Whatever looping L15-18 does is robust to the truncated-reasoning context that degrades
   the other two. This is a different claim from "programs raise accuracy" and deserves a
   dedicated experiment.
5. **Cost.** A forward pass beats 4096 tokens of generation by ~13 points at roughly 1/1000
   the compute. The 16k arm ran ~6 records/hour/job versus ~4.5/minute for the 256 arm —
   a ~60× cost difference for a strictly worse result.

**Guessing baselines for this metric** (verified empirically on the eval set): an
independent uniform guesser scores .016 at k3; a constant letter position scores exactly
0; the strongest guessing strategy — any content-consistent arbitrary rule, e.g. "always
pick the lexicographically smallest option grid" — scores .220, because it keeps the same
content across the shuffles, which is what k3 rewards. (Content rules with ties, like
"smallest cell sum", collapse to .034: ties break by position.) Against this envelope:
CoT at 256/1024 tokens (.350/.300) is above the strongest baseline; **at 4096+ tokens
(.200, .061) the reasoning model underperforms lexicographic guessing** — per-question
accuracy stays above chance, but truncated reasoning loses the cross-ordering consistency
that the dumb rule gets for free. Programs clear the envelope ~2x (A020 .475,
per-problem .429).

**How CoT falls below the .22 guessing envelope while always emitting a letter.**
Mapping every pick back to the grid it referred to (per shuffle): the model's
grid-consistency across the 3 orderings falls .367 → .350 → .233 → .091 over
256/1024/4096/16k tokens, while its accuracy *conditional on being consistent* stays
high (95/86/86/67%). k3 = consistency x conditional accuracy: at 4096 that is
.233 x .86 = .200 < .22, whereas the lexicographic guesser is consistent on 100% of
items at 22% accuracy. Mechanism: each ordering is a separate greedy generation, so the
option permutation perturbs the prompt and 4k+ greedy tokens amplify it into divergent
reasoning trajectories; the forced readout conditions on three unrelated degenerate
contexts whose shared component is the position-skewed answer-format prior (same-letter
rate rises .12 → ~.20), not the grid analysis. The model does not fall below guessing at
answering — it falls below guessing at agreeing with itself under reshuffling, which is
the property k3 prices by design. Script: `whyzero2.py`.

**Readout audit (vocab-wide).** At the forced position, the wrapper concentrates
0.999-1.000 of the model's whole-vocabulary probability mass onto exactly the four bare
letter tokens the evaluation reads, at every budget (space-prefixed letters and
grid-opening tokens get ~1e-4). So the 4-letter argmax is not a renormalised tail — it is
the model's actual answer, and the CoT numbers are not an elicitation artifact. The
full-vocab top-5 at 4096 tokens also shows the failure mode is confident wrongness
(.63-.70 on a non-gold letter), not diffuse uncertainty: the long trace talks the model
into wrong answers. Probe: `arc_cot_probe.py`, output `outputs/cot_probe.json`.

**Why k3 falls to ~0 when the answer is forced from a closed domain.** The forced readout
never reaches chance on single questions (per-ordering .678 → .600 → .517 → .424 across
256/1024/4096/16k, vs the .25 floor) — what collapses is *ordering-invariance*. Pick
histograms drift from content toward letter position (A+B take 83% of picks at 4096; gold
is uniform .25), and ~20% of high-budget items answer the same letter on all 3 shuffles,
which scores exactly 0 because the gold moves. At 256 tokens k3 (.350) beats the
independence prediction (.678^3 = .31): knowledge is shuffle-invariant. At 16k, k3 (.061)
~= .424^3: picks are near-independent across shuffles — reshuffling the options re-rolls
the answer. The k3 metric is doing its designed job of isolating ordering-invariant
content knowledge; a position-biased readout legitimately scores below the 1.6%
uniform-guessing floor.

> **Corrections logged during this run.** (a) An early revision reported .000/.250/.250 at
> 1024 tokens from the first 16 records per route and concluded a collapse to chance; at
> n=60 the row is .300/.400/.367 and there is no collapse. (b) Records accumulate in *item
> order*, so partial runs cover a prefix, and the first 28 items score .12-.23 *below* the
> remaining 32 — partial rows were therefore systematically pessimistic. Both were caught by
> re-checking the same rows at growing n (27 → 34 → 40 → 47 → 60 matched items). Any future
> partial run of this harness needs the same treatment.

## Reproducing

```bash
# data (login node; needs internet)
python prep_arc.py --split training   --out data/arc1-train-mc.jsonl
python prep_arc_oneshot.py --split training --out data/arc1-oneshot-train.jsonl
python make_arc_pool.py --discovered routes_arc.json --out pool_arc_oneshot.json

# model cache -> /data (compute nodes are offline; $HOME gets swept)
bash scripts/mdx/fetch_model.sh

# evaluation (env-parameterised launchers, resume-safe)
HF_CACHE_DIR=/data/IKOU/experiments/0371_aimo/PoLar/hf_cache \
PROBLEMS=data/arc1-train-mc.jsonl ROUTES_FILE=pool_arc_oneshot.json \
OUT_DIR=/data/IKOU/experiments/0371_aimo/PoLar/outputs/<name> \
EXTRA_ARGS="--task arc_mc --mc_consistency 3" sbatch scripts/mdx/wrap_compare.sh

python analyze_arc_mcts.py --data_root ~/polar_out/mcts_arc_mc --routes_out routes_arc.json
python verify_arc_programs.py          # lucky-guess control
python analyze_arc_loop_motifs.py      # motifs vs the proposal null
python analyze_arc_oneshot.py          # demo->test transfer
python arc_select_experiments.py       # demo-only selectors, nested CV
```

**Operational notes.** Two jobs must never share an `OUT_DIR` — they write the same
`results.shard*.jsonl` names and interleaved appends lose records. Large files go to
`/data/IKOU/experiments/0371_aimo/PoLar/`; `$HOME` is a shared 5.8 T filesystem that runs
at 100% and gets swept (it silently produced an empty problems file and killed jobs
mid-write). Results dirs that accumulate items from several runs need role filtering before
completeness checks — mixing fit-item and test-item records once dropped 85 of 229 tasks
from an analysis and produced a misleading table.

## Appendix: worked samples with the full evaluation format

### A. One test item, verbatim (`arc1e-be03b35f`, unseen eval split)

```
I will provide you with several input and output matrices. You need to find the
matrix-changing rule from it and apply it to the new input.

Example Input 1: [[1, 1, 0, 1, 1], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 1, 0, 2, 2], [1, 1, 0, 2, 2]]
Example Output 1: [[1, 0], [1, 1]]
Example Input 2: [[1, 0, 0, 1, 1], [1, 1, 0, 1, 0], [0, 0, 0, 0, 0], [1, 1, 0, 2, 2], [0, 1, 0, 2, 2]]
Example Output 2: [[0, 1], [1, 1]]
Example Input 3: [[1, 1, 0, 0, 1], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 2, 2], [1, 1, 0, 2, 2]]
Example Output 3: [[1, 0], [1, 0]]

New Input: [[1, 1, 0, 0, 1], [0, 1, 0, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 2, 2], [1, 1, 0, 2, 2]]

Which of the following is the correct output matrix for the New Input?
A. [[1, 1], [0, 0]]
B. [[0, 1], [1, 1]]
C. [[0, 0], [0, 1]]
D. [[1, 1], [1, 0]]

Answer with the letter (A, B, C, or D) of the correct output matrix.
```

The item stores 3 ordering variants with the gold at D, B, C respectively (plus 3
held-out orderings for controls). A path is correct on this task only if it picks the
gold in all three.

### B. The exact string the model scores (forced choice / "immediate" mode)

Chat template applied, `</think>` closed immediately, answer scaffold prefilled — 511
tokens for the item above:

```
<|begin_of_sentence|><|User|>{question above}

Give the final answer directly.<|Assistant|><think>
</think>

The final answer is \boxed{
```

Readout: ONE forward pass; logits at the final position; argmax restricted to token ids
[32,33,34,35] = "A","B","C","D". The vocab audit (Appendix of §7) shows 0.999-1.000 of
the whole-vocabulary mass sits on these four tokens here, so the restriction is not a
renormalisation. No decoding, no sampling; fully deterministic.

Recorded picks on this item (first ordering, gold D): full depth B, M027 B, A020 B —
all wrong; this task is one of the ~39% with no working path in the pool. Kept as the
sample deliberately: the dataset has hard items and the harness records failures as
plainly as successes.

### C. One fit item for the same task (`arc1e-be03b35f-fit0`)

Demonstration 1 held out as the query; demonstrations 2-3 stay as context; gold = demo
1's real output; **8 ordering variants** (gold letters A,C,B,C,D,B,A,D — each slot
twice). Same forced-choice scoring, but every ordering is scored (no short-circuit) and
the per-ordering P(gold) is recorded. Real evidence recorded for this task:

```
route   fit0                fit1                fit2
full    p_gold .603 (8/8)   .142 (0/8)          .108 (0/8)
M027    p_gold .611 (7/8)   .103 (0/8)          .114 (0/8)
A020    p_gold .734 (8/8)   .153 (1/8)          .076 (0/8)
```

Selection = argmax over routes of mean p_gold across fit items. Here every route's
evidence is weak on 2 of 3 demos — the demo signal correctly identifies the task as
hard, and indeed no route solves its test item.

### D. Chain-of-thought mode (`--arc_cot`)

Prompt ends `...within \boxed{}.<|Assistant|><think>\n`; greedy generation up to the
budget; answer = last `\boxed{...}` (bare letter, "(A)", or a grid matched to the
options). If the reasoning never commits (92-100% of generations at every budget), the
string `\n</think>\n\nThe final answer is \boxed{` is appended to the raw generated
token ids and the same 4-token readout is taken — the identical scaffold as mode B, so
the comparison is exact.
