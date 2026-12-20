"""The seven-model MMLU bed (§4.1): which stored arms each table cell is computed from, and every rule of
Table 6 as one function of those arms. Used by table1.py, table5.py and table6.py.

Arms of one model (one row per test query, 980 = 49 subjects x 20):
  direct  standard pass, answer scaffold pre-filled, <= 120 sampled tokens
  cot     standard pass with a 10k-token chain of thought
  pp      "Program": the subject's best searched program (search top-1), immediate mode as Direct
  cand k  the k-th best searched program (k = 0..9), used by soft-Vote10 and the stable-candidate rule
"""
from statistics import mean, median

from .. import bank
from ..selection import (ok, conf, macro, arm_hits, conf_switch, margin, crossfit, rank_switch, conf_vote,
                      oracle_query, oracle_subject, vote, subject)

MODELS = ["ds", "lm8", "min3", "q3", "q35", "gm26", "gm31"]
ARMS = {  # model: (direct, cot, program) stored-arm names
    "ds":   ("ds7b_mmlu_direct_c", "ds_mmlu_cot10k_c", "ds_mmlu_ppsearch_c"),
    "lm8":  ("lm8_mmlu_direct", "lm8_mmlu_cot10k", "lm8_cand_k0"),
    "min3": ("min3_direct_sys", "min3_mmlu_cot10k", "min3_cand_k0"),
    "q3":   ("q3_mmlu_direct_c", "q3_mmlu_cot10k_c", "q3_mmlu_ppsearch_c"),
    "q35":  ("q35_mmlu_direct", "q35_mmlu_cot10k", "q35_mmlu_ppsearch2"),   # ppsearch2 = 2nd draw of the top-1 programs
    "gm26": ("gm26_mmlu_direct", "gm26_mmlu_cot10k", "gm26_cand_k0"),
    "gm31": ("gm31_mmlu_direct", "gm31_mmlu_cot10k", "gm31_cand_k0"),
}
# arm-name pattern of the k-th candidate ("{k}" is filled in by .format); Qwen3.5's arms carry an extra "_mmlu"
CANDS = {m: f"{m}_cand_k{{k}}" for m in MODELS} | {"q35": "q35_mmlu_cand_k{k}"}
SEARCH = {"ds": "mcts_ds", "lm8": "lm8_mcts", "min3": "min3_mcts", "q3": "mcts_q3", "q35": "mmlu_mcts_q35",
          "gm26": "gm26_mcts", "gm31": "gm31_mcts"}   # model -> stored per-subject search (top-10 programs)
# Ministral's first search ignored its system prompt (a dead flag, Appendix B); its arms come from that search,
# the "search prefers standard pass" count from the redo with the system prompt.
SEARCH_COUNT = SEARCH | {"min3": "min3_mcts_redo"}
DEPTH = {"ds": 28, "lm8": 32, "min3": 34, "q3": 36, "q35": 32, "gm26": 30, "gm31": 60}   # layers; identity = range(D)
THETA_GRID = [round(.02 * i, 2) for i in range(51)]   # 0, .02, ..., 1.0: thresholds of the demonstration gate


def arms(m):
    """{"direct": arm, "cot": arm, "pp": arm} of model m, each arm {query id: row} from the bank."""
    return dict(zip(("direct", "cot", "pp"), (bank.arm(a) for a in ARMS[m])))


def demo_fitness_median(m, S):
    """Per subject: median gold probability of the standard pass over the 10 demonstrations (Eq. 1 terms),
    from the identity evidence pass where one was run, else from the search record of the identity program
    (falling back to its mean reward when the identity is not among the stored top-10, as it ran).
    The original recognised the identity as path == range(len(path)), which also matches a program that only
    drops the last layers; no stored search contains one, so requiring the full depth changes no number.
    S: {subject: search record}. Returns {subject: median fitness}."""
    if bank.exists(f"{m}_mmlu_idev"):
        by = {}
        for q, r in bank.arm(f"{m}_mmlu_idev").items():          # rows = demonstrations posed as queries
            by.setdefault(subject(q), []).append(float(r["p_gold"]))
        return {s: median(v) for s, v in by.items()}
    ident = list(range(DEPTH[m]))
    # the identity's 10 per-demonstration terms if it is in the top-10; else next() falls back to full_reward
    return {s: next((median(t["p_gold_items"]) for t in j["top"] if t["path"] == ident), j["full_reward"])
            for s, j in S.items()}


def demo_gate(A, med, theta):
    """Demonstration-gated regime: per subject, Direct if the standard pass's median demonstration fitness is
    at least theta, else CoT (theta cross-fitted over THETA_GRID). A: arms(m); med: demo_fitness_median.
    Returns {query id: correct?}."""
    return {q: ok(A["direct" if med[subject(q)] >= theta else "cot"][q]) for q in A["direct"]}


def fit_items(t):
    """Per-demonstration fitness of a stored candidate (its mean reward if the items were not stored)."""
    return t.get("p_gold_items") or [t["reward"]]


def stable_candidate(S, cands):
    """Per subject: leave one demonstration out, take the candidate with the best mean fitness on the other 9;
    the candidate winning most of the 10 folds is chosen (ties: larger total fitness, then earliest winner).
    S: {subject: search record}; cands: the 10 candidate arms, cands[k] = k-th best program.
    Returns {query id: correct?} of the chosen candidate's answers."""
    hit = {}
    for s, j in S.items():
        P = [fit_items(t) for t in j["top"][:10]]                # P[k]: per-demonstration fitness of candidate k
        wins = {}
        for i in range(10):                                     # fold i: demonstration i held out
            # mean fitness without item i; `or P[k]` keeps the single mean-reward entry of fit_items' fallback
            loo = lambda k: mean([x for xi, x in enumerate(P[k]) if xi != i] or P[k])
            k = max(range(len(P)), key=loo)                     # ties: the better-ranked (lower k) candidate
            wins[k] = wins.get(k, 0) + 1
        # most folds won, then larger total fitness; max() keeps the first-inserted (earliest) winner on full ties
        pick = max(wins, key=lambda k: (wins[k], sum(P[k])))
        hit.update({q: ok(r) for q, r in cands[pick].items() if subject(q) == s})   # this subject's queries only
    return hit


def rules(m):
    """Every Table 6 cell of model m, as macro accuracy (and two counts)."""
    A, S = arms(m), bank.searches(SEARCH[m])
    cands = [bank.arm(CANDS[m].format(k=k)) for k in range(10)]
    gold = {q: r["gt"] for q, r in A["direct"].items()}
    med = demo_fitness_median(m, S)
    # subjects whose search ranks the identity (standard pass, all DEPTH[m] layers once) first
    ident = sum(j["top"][0]["path"] == list(range(DEPTH[m])) for j in bank.searches(SEARCH_COUNT[m]).values())
    # crossfit(...)[0]: the out-of-fold accuracy (index 1 holds the parameter chosen per fold)
    return {
        "Margin, CoT default": crossfit(lambda t: margin(A, "cot", ["direct", "pp"], t))[0],
        "rank-calibrated confidence": macro(rank_switch(A, ["direct", "cot", "pp"])),
        "demonstration-gated regime": crossfit(lambda th: demo_gate(A, med, th), THETA_GRID)[0],
        "ConfSwitch {Direct,CoT,Program}": macro(conf_switch(A)),
        "Margin, Direct default, CoT/Program": crossfit(lambda t: margin(A, "direct", ["cot", "pp"], t))[0],
        "CoT (10k)": macro(arm_hits(A["cot"])),
        "confidence-weighted vote": macro(conf_vote(A, ["direct", "cot", "pp"])),   # ties / no answer -> CoT
        "2-arm ConfSwitch {Direct,CoT}": macro(conf_switch(A, ["direct", "cot"])),
        "2-arm ConfSwitch {CoT,Program}": macro(conf_switch(A, ["cot", "pp"])),
        "Margin, Direct default, Program": crossfit(lambda t: margin(A, "direct", ["pp"], t))[0],
        "Direct": macro(arm_hits(A["direct"])),
        "stable-candidate Program": macro(stable_candidate(S, cands)),
        "Program (arg-max)": macro(arm_hits(A["pp"])),
        # soft-Vote10: the 10 candidates of one search vote, weighted by their fitness x confidence
        # (weight of candidate k = its mean per-demonstration fitness; soft=1.0: a missing confidence counts as 1)
        "soft-Vote10 (one search's top-10)": macro(vote(cands, gold, lambda s, k: mean(fit_items(S[s]["top"][k])), soft=1.0)),
        "Oracle, per query (3 arms)": macro(oracle_query(A)),
        "Oracle, per subject (best arm)": oracle_subject(A),   # already a macro accuracy
        "search prefers standard pass (subjects of 49)": ident,
    }
