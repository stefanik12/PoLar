# Verification

Two questions were checked:

1. **Does this code do what the original pipeline did?** See *Code checks* below.
2. **Do the stored outputs give the numbers printed in the paper?** See *Tables* below.

Every table script prints both sides: the recomputed value, and the paper's value in brackets wherever they differ.

## Code checks (`checks/`)

| Check | What it compares | Result |
|---|---|---|
| `check_executor.py` | `programs.run_program` vs the per-family patches in `llm_depth_router/patches/`, which produced every paper number. Real weights, first 8 layers, float32, 6 programs (skips, cycles, both). | Logits bit-identical on all 10 checkpoints of all 9 families (DeepSeek/Qwen2, Llama-3.1, Ministral-3, Qwen3, Qwen3.5, Gemma-4 26B and 31B, OLMo-3, SmolLM3, Apertus). The standard pass under `run_program` equals the stock forward. |
| `check_search.py` | `search.MCTS` vs `generate_mcts.MCTS` (synthetic rewards, 4 depths × 5 seeds). | Same 300 programs, in the same order, in all 20 settings. |
| `check_readout_gpu.py` | Fitness, search and evidence pass of `mmlu.py` vs stored outputs (real models on GPU, subject *anatomy*). | Llama-3.1 and Ministral-3: the re-run search returns the stored top-10 exactly. Qwen3.5: the best program matches, but the search predates deterministic seeding, so the rest of the top-10 differs. Fitness of stored programs matches to 4 decimals; standard-pass evidence matches to 5e-7. |
| `check_readout_gpu.py` | Answer confidence (Eq. 2), stored answers re-tokenised. | 8/20, 19/20 and 20/20 match exactly. The others ended in a merged closing token (`}.`, `}\n`) that re-tokenising cannot recover; confidence is computed on the generated tokens, as originally. |
| `check_baselines_data.py` | Baseline data and labels vs stored files. | 30/30: λ selection, MindSkip calibration set, Dr.LLM labels (7 models, 0 rows differ), PoLar few-shot corpora. |
| `check_baselines_models.py` | MindSkip and Dr.LLM gates, routers, training steps and arms, and PoLar decoding, vs the original modules on truncated real checkpoints. | 54/54. Gemma-26B MindSkip gradients agree to 3e-6 relative; repeated CPU backward passes already differ by 1e-6. |
| `check_arc_bed.py`, `check_arc_search.py`, `check_arc_vote.py` | ARC beds, training-split search, pool, verification sample, Program fitting and Vote15 vs the original files and code. | Beds md5-identical. The search replays the original on 262/262 tasks. Pool and verification sample identical. Fitting and vote agree task by task with the original `arc_ensemble.py`, which was recovered from the session transcript. |
| `check_analysis*.py` | Statistics of Tables 3–4 vs the original analysis scripts. | See Tables 3 and 4 below. |

Not checked:
- **Sampled generation.** Sampling was never seeded, so arms reproduce only in distribution. Generation itself is the library's `generate`.
- **Training runs of the baselines.** One-step and few-step equivalence is checked; the full runs are not.

Library versions:
- Most arms ran under transformers 5.15.1, which the checks use.
- DeepSeek and Qwen3 (Tables 1, 5, 6) and every ARC-AGI number ran under 4.52, and that code is not re-run here.

## Tables

The recurring paper-side causes:

- **Double rounding.** A value was rounded to 4 decimals, then to 3 (e.g. .62449 → .6245 → .625).
- **Snapshot.** The paper value was read while the arm was still running.
- **Lost data.** The raw outputs were on mdx `/data/IKOU`, which has been empty since 2026-11-18. Where a number depends on them, the script prints it as unavailable.

### Table 1, Table 6 (`tables/table6.py`, `table1.py`)

All cells reproduce except:

- **Double rounding:**
  - Llama "Margin, CoT default" (.6245, printed .625)
  - DeepSeek rank-calibrated (.3245)
  - Qwen3 CoT (.7235)
  - Llama 2-arm {Direct,CoT} (.5235)
  - Llama per-query oracle (.7735)
- **Averages.** The ConfSwitch average was taken over already-rounded cells: .6955, printed .696.
- **ΔCoT.** Three values differ by .001: +.0195, −.0085 and −.0188, printed +.019, −.009 and −.018.
- **"+ on" counts:**
  - Margin, CoT default beats CoT on 4 of 7 models, not 5; §4.1 itself says four.
  - 2-arm {CoT,Program} beats CoT on 3 of 7, not 2.
- **Mislabelled row.** Table 1's row "ConfSwitch {CoT,Program}" holds the three-arm {Direct,CoT,Program} values.
- **Baseline rows** come from Table 7; see there.

Definitions as run, where they differ from the text:
- **Margin.** It switches when the challenger's confidence is *at least* the default's + τ, so at τ = 0 ties go to the challenger. The τ grid has 10 values: {0, .001, .002, .005, .01, .02, .05, .1, .2, .5}.
- **Rank-calibrated.** It uses percentiles over the test set and is not cross-fitted.
- **Demonstration-gated.** For DeepSeek (23 subjects) and Qwen3 (1 subject) it falls back to the *mean* demonstration fitness when the standard pass is not among the stored top-10.
- **Ministral-3's arms** come from its first search, which ignored the system prompt (49/49 subjects chose the standard pass). The "46" in Table 6 is from the redo.
- **Fitness on MMLU.** It is the length-normalised probability of the gold option *text*, not normalised over the options. Eq. 1's text and Appendix F describe it as contrastive.
- **Sampling differs between arms** for Qwen3/Qwen3.5 (CoT uses the thinking-mode card) and Ministral (its CoT ran without the system prompt).

### Table 2 (`tables/table2.py`)

Reproduced:
- **Standard pass .271.**
- **Program .429**, as the stored summary of the fitting run.
- **Appendix C:**
  - bed counts 262 / 177 / 1317
  - training .309, 82/181, 38/181, 119/333, 7/524
  - pool composition
  - fixed programs .446 / .475
  - Qwen3-8B .733 / .699 / .699

Differences and gaps:
- **Random guessing .200.** No source found. The strongest content rule gives .220 (the text says 22%), and uniform guessing gives .016.
- **CoT .350.** This is from 60 *training* tasks and its raw data is lost. The budget-0 value on those 60 tasks, .317, reproduces. The only CoT runs on the evaluation split (transformers 5) are *below* the standard pass: .288 and .254 vs .311.
- **Vote .540.** It is on N = 176, and its raw data is lost. It is also inflated by a scoring flaw in the original recipe:
  - The recipe reads the gold letters from the test record of the first program, A000.
  - That record stops at A000's first miss, so only the orderings A000 reached were checked.
  - On the surviving 60-task data this raises the vote from .400 to .517.
  - `arc.vote15` reproduces this behaviour and documents it.
- **Oracle .605.** This is the existence bound of the one-shot *training* study (raw data lost), not an evaluation-split number. The evaluation-split pool oracle is .864.
- **Pool composition.** 56 programs are motif-designed, not 57 (the 57 counts the standard pass). The 39 searched programs were not verified: 13 survived verification.
- **Bed.** It has no colour legend.
- **Orderings.** DeepSeek is scored on the selection orderings (`variants`), not on the held-out orderings.

### Tables 3 and 4 (`tables/table3.py`, `table4.py`)

Both scripts need numpy. The small inputs are banked (`t3_*`, `t4_*`). Two rows read large host-side tensors, through the environment variables documented in `analysis.py`; without them they print "–":
- the Qwen3.5 cycle queries, on llmc-gpu-1
- the 7.6 GB of decision-point anchors, on llmc-gpu-1

**Table 4: 0 cells differ.** Cosine .261 / .187 / +.069 [+.050, +.081] / 69% / .654; Mahalanobis 13.92 / 13.37 / +.46 [−.07, +1.13] / 54% / .554; both control rows. Definitions as run:
- **Cosine** is measured in the full hidden space; only Mahalanobis uses the 256-dimensional subspace.
- **"Layer-27"** is each program's last executed layer.
- **The control rows** use GSM8K pairs at the block exit, and their 0% / 100% are the Mahalanobis shares.

**Table 3(a): 3 cells differ.**
- ".00 vs .14" pairs the repairs' value for layer 27 *alone* with the rejected programs' value for layers 26–27. The repairs' value for layers 26–27 is .027.
- The fixed-cycle row reads .259 / .192 / .115 / .071, printed .258 / … / .070. No subset of routes gives the printed values.

Every other row reproduces exactly. Labels that differ from the code:
- **"Is the fix direction generic?" and "Is repair decodable?"** were computed on Qwen3.5-9B / MMLU, not on DeepSeek / GSM8K as the caption says.
- **"99%"** counts all valid programs, not only repairs; repairs only gives 98.9%.
- **The three validity-scorer AUCs** come from two different feature matrices.
- **Appendix G's "±4 layers" filter** is not applied by the probe.

**Table 3(b), MMLU / Qwen3.5 column: 0 cells differ.** As computed:
- **The offset-0 excess** is a frequency over 380 whole chains, not over the 213 split prefixes the caption names. Both variants use residualised queries.
- **"≈9.5 dimensions"** is the top-1,122-coordinate block. Over all coordinates the value is 23.2.
- **"Within item"** prints the pooled estimate. The within-item value is +.0026 [−.0039, +.0093].
- **The decision-point bound** (−.0001 [−.0025, +.0022] on 92,101 cases; the 1.3M counts all 18 anchors) reproduces on llmc-gpu-1.

**Table 3(b), GSM1k / DeepSeek column: raw data lost.** According to the report of that study:
- The printed +.17 / +.18 come from a superseded run; the final run gives +.149 / +.167.
- The other two cells come from different variants of the final run.

Not verified:
- the feature matrix behind the .804 / .758 AUCs (never stored)
- the pair selection on the full DART-Math pools (deleted)
- the CoT and anchor generation steps (outputs read from the hosts)

### Table 5 (`tables/table5.py`)

All cells reproduce except Qwen3 CoT (double rounding, .7235).

The paper prints "–" for Qwen3 Vote15, but the run exists: .699.

Scoring conventions differ between rows, as the original scorers had them:
- The Vote15 rows count a query correct on normalised exact match only.
- The other rows use `selection.ok`.

### Table 7 (`tables/table7.py`)

All cells reproduce except two Gemma-26B cells, both snapshots of arms that were still running:

| Cell | Paper | Snapshot | Finished arm |
|---|---|---|---|
| Dr.LLM few-shot | .789 | 21 rows | .848 |
| PoLar few-shot | .850 | 480 rows, micro-averaged | .846 |

The averages move with them: Dr.LLM .632 instead of .623, PoLar .659 instead of .660.

Facts the table does not show (all in `baselines/README.md`):
- **PoLar predictor.** Its top-1 program is the standard pass on 980/980 queries in every arm.
  - Its transfer-vs-few-shot gap on Llama comes from a missing system prompt, not from routing.
- **Dr.LLM:**
  - Its arms are greedy, while Direct is sampled.
  - Its Gemma routers always execute.
  - Its training features use a different prompt from its test features.
- **MindSkip:**
  - Its transfer routers were trained with gradient checkpointing on every model.
  - Gemma had no λ sweep.
  - The few-shot Gemma-31B router is not capacity-matched.
- **PoLar release flags.** The flags listed in the release documentation were not used.

### Tables 8 and 9 (`tables/table8.py`, `table9.py`)

Table 8 (OLMo-3) reproduces except:

| Cell | Paper | Recomputed | Cause |
|---|---|---|---|
| 15% rung hindsight oracle | .745 | .777 | computed when only candidates 0–6 had finished |
| 15% rung null | .860 | .897 | same |
| 5% rung null | .870 | .869 | earlier null with the standard pass held fixed |
| SFT null | .983 | .982 (.98250) | rounding |

- **Δvote.** It subtracts a Direct scored by answer match only, so it differs by .001–.003 on 25%, 50%, 100% and DPO.

Table 9 (SmolLM3): every flagged cell is double rounding, ±.001.

Apertus:
- The first three rungs reproduce.
- The text says the ladder was paused after three rungs, but all eight have finished; the script prints all of them.
- "5.7/15.2/24.7% of its 15T tokens" are fractions of training *steps*. The token fractions are 4.2/11.2/18.2%.

Other text claims that do not hold on the data:
- **SmolLM3 base confidence:** the median is .622, not .64.
- **"Non-identity winners on a third of subjects at every rung"** fails from stage 3 on: 41/36/47/43/45 of 49 subjects choose the standard pass.
- **"Up to +.014 arbitration on post-training rungs"** comes from a superseded margin scorer; the canonical scorer gives at most +.007.
- **Bolding** does not follow the caption's rule (bold = above the standard pass by more than .01):
  - 50% Vote15 is bold at +.007.
  - DPO sVote15 (+.012) is not bold.
  - Base ConfSwitch and Margin are not bold.

Definition as run:
- **Draw 2 of the Transferable Oracle.** It re-sampled only the queries an arm got right in draw 1. That is exact for this oracle.
- **Its independence from draw 1** rests on a different sharding, not on a new seed.
