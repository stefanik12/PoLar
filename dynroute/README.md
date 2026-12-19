# dynroute — code for "Dynamic Routing as a New Dimension for Test-time Versatility of LLMs"

Compact, commented code behind every table of [arXiv 2610.04751](https://arxiv.org/abs/2610.04751), rewritten from
the research scripts at the top level of this repository and checked against them. The original scripts are left
untouched; this folder replaces them for reading and re-running.

## Start here

Every table has one script. It recomputes the table from the stored outputs in `bank/` and prints it next to
the values printed in the paper; a cell that differs shows the paper value in brackets.

```bash
python -m dynroute.tables.table6        # pure Python 3.9+, no GPU, no dependencies, a few seconds
```
Tables 1, 2 and 5–9 need nothing beyond Python. Tables 3 and 4 need numpy; two rows of Table 3 also need large
tensors that stay on the compute hosts (see `analysis.py`).

| Paper | Script | Computed from |
|---|---|---|
| Table 1 — MMLU, seven models | `tables/table1.py` | rows of Tables 6 and 7 |
| Table 2 — ARC-AGI, DeepSeek-R1 7B | `tables/table2.py` | `arc.py`, `bank/arc_*` |
| Table 3 — what helpful programs do | `tables/table3.py` | `analysis.py`, `bank/t3_*` |
| Table 4 — out-of-distribution distances | `tables/table4.py` | `analysis.py`, `bank/t4_*` |
| Table 5 — aggregation ablation | `tables/table5.py` | `tables/mmlu7.py`, bagged members |
| Table 6 — all selection rules | `tables/table6.py` | `tables/mmlu7.py` |
| Table 7 — trained baselines | `tables/table7.py` | baseline arms; pipelines in `baselines/` |
| Table 8 / Figure 2 — OLMo-3 trajectory | `tables/table8.py` | `tables/ladders.py` |
| Table 9 / Figure 2 — SmolLM3 trajectory | `tables/table9.py` | `tables/ladders.py` |

What reproduces and what does not, cell by cell: [VERIFICATION.md](VERIFICATION.md).

## The method in six files (reading order)

1. **`programs.py`** — a program is the list of layer indices the model executes (skips and cycles of the
   pretrained layers, §3.1). `run_program(model, path)` makes the unmodified Hugging Face forward execute it
   (one context manager for every model family; bit-identical to the per-family patches that produced the paper).
2. **`prompts.py`** — the query format and the answer scaffold `The final answer is \boxed{`, per model family.
3. **`readout.py`** — one forward pass gives the fitness of Eq. 1 (gold probability, teacher-forced), the answer and
   its confidence (Eq. 2); the CoT arm reads its answer after a chain of thought.
4. **`search.py`** — the Monte-Carlo tree search over programs with Eq. 1 as reward (300 programs per subject).
5. **`mmlu.py`** — runs the experiments: per-subject search, the Direct / Program / CoT arms, evidence passes,
   15-member bagging. `models.py` holds each model's checkpoint, scaffold, system prompt and sampling.
6. **`selection.py`** — the selection rules of §3.3–3.4 on stored arms: ConfSwitch, Margin with cross-fitting,
   votes, oracles, the Transferable Oracle and the independence null.

Other parts:
- `baselines/` — MindSkip, Dr.LLM and the PoLar predictor as they ran for Table 7 (`baselines/README.md`).
- `arc.py` — textual ARC-AGI: bed construction, forced-choice scoring, program pool, fitting and voting (Table 2).
- `analysis.py`, `analysis_extract.py` — the statistics of §5 and the steps that extracted their inputs (Tables 3–4).
- `bank.py`, `bank_export.py` — the stored outputs, and where each came from (`bank/SOURCES.json`, `bank/arc_sources.json.gz`).
- `checks/` — equivalence checks of this code against the original pipeline (`check_executor`, `check_search`,
  `check_readout_gpu`, `check_baselines_*`, `check_arc_*`, `check_analysis*`).

## Data

`bank/` holds, per arm, only the fields the tables read (≈30 MB, gzipped JSON lines): `id`, `answer`, `gt`,
`correct`, `ans_conf`, `p_gold`, and per search the stored top-10 programs with their per-demonstration fitness.
Names are the original output-directory names. Model weights and the large intermediate tensors of §5 are not
included; the scripts that need them say where they live.

## Tests

```bash
python -m pytest dynroute/tests -q        # needs pytest, numpy, torch, transformers 5.x; scikit-learn and scipy as references
```
Model-level tests run on tiny randomly initialised models of each family (built from the real configs, CPU,
seconds); tokenizers come from the local Hugging Face cache, and tests needing one skip without it. Every test
name states the behaviour it checks; non-obvious tests say in their docstring why the behaviour matters.

| File | What it checks |
|---|---|
| `test_programs.py` | program construction; execution equals the original per-family patches and a physically rebuilt model (mergekit-style passthrough); the model is restored afterwards |
| `test_prompts.py`, `test_readout.py` | chat templates and scaffolds; Eq. 1 fitness against a direct computation, incl. the context/continuation token boundary; answer cut-off and Eq. 2 confidence; `\boxed{}` extraction; cache-free generation for programs; budget forcing |
| `test_search.py` | budget, action-space constraints, determinism, UCT choice, backpropagation; identical to the original MCTS |
| `test_selection.py` | answer matching; macro accuracy; ConfSwitch / Margin tie rules; cross-fitting without leakage; votes (unit weights = majority, earliest wins ties, normalisation first); oracles and the null |
| `test_selection_corner_cases.py` | each selection rule against its description in the paper on hand-built corner cases (missing confidences, ties, empty answers, zero weights, whitespace variants), noting where the code follows the run rather than the wording; properties on random arms (every rule within the oracle, Margin at large tau = its default, Margin at tau 0 vs ConfSwitch differ only on ties, luck >= 0) |
| `test_table_rules.py` | the composite rules of the tables: demonstration-gated regime, stable-candidate Program, ConfSwitch with Vote15, and every column of one ladder rung on a toy bank |
| `test_bank.py`, `test_mmlu.py` | export and loading of stored outputs; model registry; the runner end to end on a tiny model; the bagging design (held-out pairs, seeds) |
| `test_tables.py` | every table differs from the paper in exactly the cells documented in VERIFICATION.md |
| `test_arc.py`, `test_analysis*.py`, `test_baselines_*.py` | ARC-AGI bed, scoring, pool and vote; the statistics of §5 against scikit-learn / scipy; MindSkip, Dr.LLM and PoLar baselines |

Test scenarios were taken from comparable projects: answer extraction in lm-evaluation-harness, ranking metrics in
scikit-learn, vote aggregation in self-consistency libraries, MCTS test practice, Hugging Face tiny-model and
chat-template tests, mergekit layer passthrough, Mixture-of-Depths / Router-Tuning routing invariants.

## Re-running experiments

```bash
export DYNROUTE_RUNS=runs                       # outputs, named like the stored ones
python -m dynroute.mmlu lm8 search              # per-subject search -> runs/lm8_mcts/
python -m dynroute.mmlu lm8 arm direct --shard 0/4
python -m dynroute.mmlu lm8 arm cand:0          # "Program"
python -m dynroute.mmlu lm8 arm cot
python -m dynroute.mmlu lm8 search 3            # bagging member 3 -> runs/bag_lm8_m3/
```
Requires `torch` and `transformers` 5.x (the experiments ran 5.15.1; DeepSeek and Qwen3 arms of Tables 1/5/6 ran
earlier under 4.52). Non-identity programs run without a KV cache.
