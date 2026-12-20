"""Table 5: aggregation ablation on MMLU for DeepSeek-R1-Distill-Qwen-7B and Qwen3-8B (Appendix B "Bagging").

    python -m dynroute.tables.table5
Bagging: member m searched programs on 8 of the subject's 10 demonstrations (held-out pair PAIRS[m], seed 13+m)
and answers every test query with its best program (arm bagarm_<model>_m<m>). Its vote weight is the mean
gold probability of that program on its two held-out demonstrations (arm oobev_<model>_m<m>).
  Vote15        weighted majority of the 15 members' answers
  soft-Vote15   weights also multiplied by each member's confidence in its answer
  ConfSwitch {Direct,CoT,Vote15}   ConfSwitch where the third arm is the Vote15 answer, carrying the highest
                confidence among the members that voted for it (as run: arms without a confidence are left out,
                and confidence ties go to the alphabetically larger answer)
Vote15 / soft-Vote15 / ConfSwitch-Vote15 are scored by normalised exact match only (selection.vote), the other
rows by selection.ok, as in the paper's scorers.
"""
from collections import defaultdict

from .. import bank
from ..selection import macro, normalize, vote, subject
from .common import show
from .mmlu7 import rules, arms

PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 2), (1, 4), (3, 6), (5, 8), (7, 9),
         (0, 3), (1, 5), (2, 7), (4, 9), (6, 8)]     # each demonstration is held out three times
PAPER = {  # DeepSeek, Qwen3
    "Direct (standard pass)": [.242, .747], "CoT (10k tokens)": [.294, .724],
    "Program (single fitted program)": [.310, .614], "soft-Vote10 (one search's top-10)": [.298, .659],
    "Vote15 (bagged, hard majority)": [.407, None], "soft-Vote15 (bagged, confidence-weighted)": [.412, .719],
    "ConfSwitch {Direct,CoT,Program}": [.329, .750], "ConfSwitch {Direct,CoT,Vote15}": [.410, .740],
    "Margin (CoT default; Direct,Program)": [.327, .750],
}


def conf_switch_vote15(A, members, w):
    """ConfSwitch {Direct,CoT,Vote15} as run (see the module docstring). A: arms(m); members: the 15 member arms;
    w: {subject: {member: weight}}. Returns {query id: correct?} by normalised exact match."""
    out = {}
    for q, d in A["direct"].items():
        votes, rep = defaultdict(float), {}
        for m, arm in enumerate(members):          # hard Vote15, remembering each answer's most confident voter
            r = arm.get(q)
            a = normalize(r and r.get("answer"))   # a member without a row for q gives "" and does not vote
            if a:
                votes[a] += w.get(subject(q), {}).get(m, 0.0)   # no held-out evidence -> weight 0
                # strict >: on equal confidence the earlier member stays the representative
                if a not in rep or (r.get("ans_conf") or 0) > (rep[a].get("ans_conf") or 0):
                    rep[a] = r
        # (confidence, answer) of Direct and CoT; an arm without a confidence is left out
        cands = [(r["ans_conf"], normalize(r.get("answer"))) for r in (d, A["cot"][q]) if r.get("ans_conf") is not None]
        if votes:
            v = max(votes, key=votes.get)          # the Vote15 answer (weight ties: the answer voted first)
            if rep[v].get("ans_conf") is not None:
                cands.append((rep[v]["ans_conf"], v))
        # tuple max: highest confidence, ties to the alphabetically larger answer; no candidate -> wrong
        out[q] = bool(cands) and max(cands)[1] == normalize(d["gt"])
    return out


def compute(m):
    """Every Table 5 row for model m ("ds" or "q3"): the single-arm and Table 6 rows from mmlu7.rules, the
    bagged rows from the 15 members."""
    r, A = rules(m), arms(m)
    members = [bank.arm(f"bagarm_{m}_m{k}") for k in range(15)]
    w = bank.held_pair_weights(f"oobev_{m}_m{{m}}", PAIRS)   # "{m}" left for held_pair_weights to fill per member
    gold = {q: x["gt"] for q, x in A["direct"].items()}
    weight = lambda s, k: w.get(s, {}).get(k, 0.0)            # member k's weight in subject s; 0 if missing
    return {
        "Direct (standard pass)": r["Direct"], "CoT (10k tokens)": r["CoT (10k)"],
        "Program (single fitted program)": r["Program (arg-max)"],
        "soft-Vote10 (one search's top-10)": r["soft-Vote10 (one search's top-10)"],
        "Vote15 (bagged, hard majority)": macro(vote(members, gold, weight)),
        "soft-Vote15 (bagged, confidence-weighted)": macro(vote(members, gold, weight, soft=0.0)),   # missing conf = 0
        "ConfSwitch {Direct,CoT,Program}": r["ConfSwitch {Direct,CoT,Program}"],
        "ConfSwitch {Direct,CoT,Vote15}": macro(conf_switch_vote15(A, members, w)),
        "Margin (CoT default; Direct,Program)": r["Margin, CoT default"],
    }


if __name__ == "__main__":
    res = {m: compute(m) for m in ("ds", "q3")}
    show("Table 5: aggregation ablation on MMLU (macro accuracy)", ["ds", "q3"],
         [(k, {m: res[m][k] for m in res}) for k in PAPER], PAPER)
