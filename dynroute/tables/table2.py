"""Table 2: textual ARC-AGI-1, DeepSeek-R1-Distill-Qwen-7B (paper §4.2), and the ARC numbers of Appendix C.

    python -m dynroute.tables.table2          (pure python; bed, scoring, fitting, vote: dynroute/arc.py)
Accuracy = share of tasks whose gold grid is picked under all 3 option orderings (k=3). As it ran, the
DeepSeek numbers of the paper are scored on the items' stored orderings `variants` (never used for selection
on the evaluation split), not on the `verify_variants` the paper calls "held-out orderings"; the tf5 reruns
listed as supplementary rows use `verify_variants`.

What the paper's table mixes (the caption says "unseen evaluation split (177 tasks)"):
  - CoT .350 is from the thinking-budget sweep on 60 TRAINING tasks (tf4.52); the only CoT run on the
    evaluation split (tf5 rerun) is below the standard pass there (.288 at 256 tokens vs .311).
  - Vote .540 is on 176 tasks (the task with a single fit item is dropped), Standard/Program on 177
    (at N=176 they are .273/.432); the .540 recipe also checks only the orderings the first pool program
    reached (arc.vote15), which on the surviving 60-task data inflates the vote from .400 to .517.
  - Oracle .605 is not on this split: it is the strict existence bound (correct on all 6 orderings) over the
    458 one-shot items of the TRAINING-split transfer study. The evaluation-split pool oracle is .864
    (stored summary; .869 at N=176).
  - Random guessing .200 matches nothing found: uniform guessing is 1/64 = .016, the best content rule .220.

Raw data lost: the evaluation-split fit evidence and 96-program test logs (arc_fitdemos_eval_q0-3,
arc_evalfull_A/B), the CoT budget sweep (arc_cot_budget_*, arc_cot_*), the complete one-shot held-out logs
and arc_demo_evidence lived on mdx /data/IKOU/experiments/0371_aimo (gone since 2026-11-18). Those rows print
the stored summary (mdx ~/polar_out/fitdemos_analysis.json, written by analyze_fitdemos.py) or "lost".
"""
import math
from collections import defaultdict

from .. import arc, bank
from .common import show

PAPER = {
    "random guessing (content rule: lexicographically smallest option)": [.200],
    "standard pass": [.271],
    "CoT, best budget (256 tok), 60 TRAINING tasks [raw data lost]": [.350],
    "  budget 0 on the same 60 tasks": [.317],
    "Program fitted on the task's demonstrations [stored summary]": [.429],
    "+ Vote15 over programs from demonstrations, N=176 [raw data lost]": [.540],
    "Oracle = existence bound on one-shot TRAINING items [raw data lost]": [.605],
}
APPENDIX = {
    "training tasks kept (of 400)": [262], "evaluation tasks kept (of 400)": [177],
    "orderings in the bed (3 per task)": [1317],
    "standard pass, training split": [.309],
    "search: misses labelled repaired (of 181)": [82], "verified: misses repaired (of 181)": [38],
    "'valid' programs surviving held-out orderings (of 333)": [119],
    "rejected programs surviving (of 524)": [7],
    "verified repairs: pure cycles": [25], "verified repairs: cycle+skip": [31], "verified repairs: pure skips": [0],
    "pool programs": [95], "pool: motif-designed": [57], "pool: searched": [39],
    "pool: searched programs that survived verification": [None],
    "best fixed program, cross-fitted (200 splits) [stored summary]": [.443],
    "fixed cycle over layers 15-18 (M027)": [.446],
    "fixed cycles 1-4 + 16-17, skip 23 (A020)": [.475],
    "CoT budget 0 / 60 training tasks": [.317], "cycle 15-18 (M027), budget 0": [.433],
    "Qwen3-8B standard pass (176 tasks, tight bed)": [.733],
    "Qwen3-8B searched-fitted program": [.699], "Qwen3-8B vote of searched-fitted programs": [.699],
}
LOST = {  # number in the paper -> why it cannot be recomputed
    "CoT 256/1024/4096 = .350/.300/.200, per-ordering .678/.600/.517, budget forcing 92-100%":
        "arc_cot_budget_* (tf4.52, mdx /data) lost; tf5 reruns above",
    "Program better on 34 / worse on 6, p=8e-6": "arc_fitdemos_eval_q*, arc_evalfull_* lost (sign test of 34/6 gives p=8.4e-6)",
    "Vote15 .540, better on 22 / worse on 3 vs Program": "same logs lost; recipe = arc.vote15, checked in checks/check_arc_vote.py",
    "Oracle .605 (existence bound)": "complete one-shot held-out logs (arc_oneshot_verfull on /data) lost",
    "selection curve .316/.328/.333 and .424/.429/.429; 23 distinct programs": "arc_fitdemos_eval_q*, arc_evalfull_* lost",
    "worst-case confidence wins 187/200 folds": "arc_demo_evidence lost",
    "M027 at 256/1024/4096 = .467/.400/.333; 16k arm .074 on 27 eval tasks": "arc_cot_budget_*, arc_cot_evalsplit lost",
    ".999-1.000 letter mass (vocabulary audit)": "arc_cot_probe output lost",
}


def k3(rows, route=None, ids=None):
    """Share of tasks correct on all orderings, for one route of an arm (optionally a subset of task ids).
    rows: one row per task with `correct` (all orderings right) and, in multi-route arms, `route_id`."""
    # rows without route_id are standard-pass rows ("full"); route=None selects them
    hit = [r["correct"] for r in rows if r.get("route_id", "full") == (route or "full") and (ids is None or r["id"] in ids)]
    return sum(hit) / len(hit)


def guess(bed):
    """Share of bed items on which the content rule (lexicographically smallest option) is right on every
    ordering (arc.lex_guess)."""
    return sum(map(arc.lex_guess, bed)) / len(bed)


def search_counts():
    """MCTS (raw labels) and held-out verification on the 262 training tasks. Returns {Appendix C row: value}."""
    S = bank.searches("arc_mcts_arc_mc")              # {task: {initial_score, evaluated: [(path, _, correct)]}}
    full = list(range(arc.D))                         # the standard pass
    full_ok = {t: v["initial_score"] >= 1 for t, v in S.items()}   # standard pass correct on the search orderings
    misses = [t for t, ok in full_ok.items() if not ok]
    # raw label: some non-standard program the search evaluated was correct on the 3 search orderings
    raw = [t for t in misses if any(c and p != full for p, _, c in S[t]["evaluated"])]
    # held-out control: group "discovered" = search-valid programs, "null" = search-rejected ones (arc.verify_sample)
    V = bank.searches("arc_verify")
    # number of programs of group g that are right on the held-out orderings
    surv = lambda g: sum(r["survived"] for r in V if r["group"] == g)
    # verified repairs: search-valid programs that survive, on tasks the standard pass misses
    reps = [r for r in V if r["group"] == "discovered" and r["survived"] and not full_ok[r["id"]]]
    kinds = defaultdict(int)
    for r in reps:
        kinds[arc.kind(r["path"])] += 1               # "loop" (repeats only), "mix" (repeats + skips), "skip"
    pool = bank.searches("arc_pool_arc_oneshot")      # [{id, type, path}]: "full", motif M000.., searched A000..
    survivors = {tuple(r["path"]) for r in V if r["group"] == "discovered" and r["survived"]}
    return {"standard pass, training split": sum(full_ok.values()) / len(S),
            "search: misses labelled repaired (of 181)": len(raw),
            "verified: misses repaired (of 181)": len({r["id"] for r in reps}),   # distinct tasks
            "'valid' programs surviving held-out orderings (of 333)": surv("discovered"),
            "rejected programs surviving (of 524)": surv("null"),
            "verified repairs: pure cycles": kinds["loop"], "verified repairs: cycle+skip": kinds["mix"],
            "verified repairs: pure skips": kinds["skip"],
            # - 1: the pool's first entry is the standard pass itself; ids start with M (motif) or A (searched)
            "pool programs": len(pool) - 1, "pool: motif-designed": sum(r["id"][0] == "M" for r in pool),
            "pool: searched": sum(r["id"][0] == "A" for r in pool),
            "pool: searched programs that survived verification": sum(tuple(r["path"]) in survivors for r in pool if r["id"][0] == "A")}


def qwen3_fitted():
    """Qwen3-8B on the tight-distractor bed, held-out orderings (arc1_fitted_verdict.py). Candidates per task =
    its own search's top-10 (arc_mcts_q3, 150 rollouts on its demonstrations) + identity, each scored on the
    test (arms arc_q3_arc_fitted_c<k>). Program = the search's best candidate (c0). As it ran, the 'vote' is a
    weighted majority over the members' CORRECTNESS, not over their letters: fold members m=0..14 pick the
    candidate with the best mean P(gold) on demonstration cells ci % 15 != m (identity scored by its search
    reward), weighted by the same on ci % 15 == m.
    Returns {Appendix C row: value}."""
    # fit[k] = {task id: correct on the test} for candidate k = 0..9 and the identity "id"
    fit = {k: {r["id"]: r["correct"] for r in bank.rows(f"arc_q3_arc_fitted_c{k}")} for k in list(range(10)) + ["id"]}
    search, tasks = bank.searches("arc_mcts_q3"), sorted(fit["id"])
    vote = 0
    for t in tasks:
        j, votes = search[t.replace("arc1e-", "")], defaultdict(float)   # search records are keyed without "arc1e-"
        for m in range(15):                                              # fold member m
            # in-fold mean P(gold) per candidate; the one-element list binds tr, and `if tr` drops candidates
            # without in-fold demonstration terms
            scores = {k: sum(tr) / len(tr) for k, c in enumerate(j["top"][:10])
                      for tr in [[p for ci, p in enumerate(c.get("p_gold_items") or []) if ci % 15 != m]] if tr}
            scores["id"] = j["full_reward"]
            bk = max(scores, key=scores.get)             # member's pick; ties: the better-ranked candidate
            # held-out terms of the pick (cells ci % 15 == m); the identity has none stored
            held = [p for ci, p in enumerate((j["top"][bk].get("p_gold_items") if bk != "id" else None) or []) if ci % 15 == m]
            # the member votes for its pick's correctness on t, with weight = held-out mean, else the search reward
            votes[bool(fit[bk].get(t))] += sum(held) / len(held) if held else (j["full_reward"] or 0.0)
        # task counted correct if True carries the larger weight (on a tie, max() keeps the first key voted)
        vote += bool(votes) and max(votes, key=votes.get)
    n = len(tasks)
    return {"Qwen3-8B standard pass (176 tasks, tight bed)": k3(bank.rows("arc_q3_arc_test")),
            "Qwen3-8B searched-fitted program": sum(fit[0][t] for t in tasks) / n,
            "Qwen3-8B vote of searched-fitted programs": vote / n,
            "  identity arm of that same fitted pass": sum(fit["id"].values()) / n,
            "  oracle over the 11 candidates": sum(any(fit[k].get(t) for k in fit) for t in tasks) / n}


def compute():
    """Returns (Table 2 rows, tf5 supplementary rows, Appendix C rows, other fixed programs), each {label: value};
    None marks a number whose raw data is lost."""
    # bed items (one per kept task, with its orderings) and the stored summary of analyze_fitdemos.py
    ev, tr, summ = bank.rows("arc_bed_eval"), bank.rows("arc_bed_train"), bank.searches("arc_fitdemos_analysis")
    first60 = {r["id"] for r in tr[:60]}                       # data/arc1-train-mc-60.jsonl = first 60 tasks
    fixed = bank.rows("arc_evalsplit_routes")                  # fixed pool programs on the eval split, by route_id
    t2 = {
        "random guessing (content rule: lexicographically smallest option)": guess(ev),
        "  uniform guessing (1/4)^3": .25 ** 3,
        "standard pass": k3(bank.rows("arc_base_eval")),
        "CoT, best budget (256 tok), 60 TRAINING tasks [raw data lost]": None,
        "  budget 0 on the same 60 tasks": k3(bank.rows("arc_base_train"), ids=first60),
        "Program fitted on the task's demonstrations [stored summary]": summ["sel"],
        "+ Vote15 over programs from demonstrations, N=176 [raw data lost]": None,
        "Oracle = existence bound on one-shot TRAINING items [raw data lost]": None,
        "  eval-split pool oracle, 95 programs [stored summary]": summ["oracle"],
        "  standard pass [stored summary]": summ["full"],
    }
    # tf5 reruns scored on verify_variants: standard pass, then CoT at thinking budgets 256 and 1024
    tf5 = {"177 evaluation tasks: standard / CoT 256 / CoT 1024": [k3(bank.rows(a)) for a in ("arc_std_eval177", "arc_coteval177_b256", "arc_coteval177_b1024")],
           "60 training tasks: standard / CoT 256 / CoT 1024": [k3(bank.rows(a)) for a in ("arc_test60", "arc_cotfull_b256", "arc_cotfull_b1024")]}
    app = {"training tasks kept (of 400)": len(tr), "evaluation tasks kept (of 400)": len(ev),
           "orderings in the bed (3 per task)": sum(len(r["variants"]) for r in tr + ev), **search_counts(),
           # summ["crossfit"]: 200 random half splits of the tasks; the best fixed pool program on one half is
           # scored on the other (both directions), averaged (analyze_fitdemos.py)
           "best fixed program, cross-fitted (200 splits) [stored summary]": summ["crossfit"],
           "fixed cycle over layers 15-18 (M027)": k3(fixed, "M027"),
           "fixed cycles 1-4 + 16-17, skip 23 (A020)": k3(fixed, "A020"),
           "CoT budget 0 / 60 training tasks": t2["  budget 0 on the same 60 tasks"],
           "cycle 15-18 (M027), budget 0": k3(bank.rows("arc_3demo_routes"), "M027", first60),   # same 60 tasks
           **qwen3_fitted()}
    others = {f"fixed {r}": k3(fixed, r) for r in ("M047", "A029", "A003")}
    return t2, tf5, app, others


if __name__ == "__main__":
    t2, tf5, app, others = compute()
    show("Table 2: textual ARC-AGI-1, DeepSeek-R1-Distill-Qwen-7B (k=3; 177 evaluation tasks unless noted)",
         ["accuracy"], [(k, {"accuracy": v}) for k, v in t2.items()], PAPER)
    print("supplementary, tf5 rerun on held-out orderings (verify_variants), full depth:")
    for k, v in tf5.items():
        print(f"  {k:<58}" + " / ".join(f"{x:.3f}"[1:] for x in v))   # [1:] drops the leading 0
    show("Appendix C: ARC numbers", ["value"], [(k, {"value": v}) for k, v in app.items()], APPENDIX)
    print("other fixed programs on the evaluation split: " + ", ".join(f"{k} {v:.3f}" for k, v in others.items()))
    print("\nNot recomputable (raw data lost):")
    for k, why in LOST.items():
        print(f"  {k}: {why}")
    # two-sided sign test, 34 better vs 6 worse of 40: 2 * P(Binomial(40, 1/2) <= 6)
    print(f"  (sign test 34 vs 6: p = {2 * sum(math.comb(40, i) for i in range(7)) / 2 ** 40:.1e})")
