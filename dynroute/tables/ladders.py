"""Training-trajectory ladders (§4.3, Appendix E): the same protocol on checkpoints along a training run.

Per rung (tag, e.g. "ol_base"): the standard pass (arm <tag>_direct), the subject's 10 searched programs
(arms <tag>_cand_k0..9, search <tag>_mcts), on OLMo the 15 bagged members (bagarm_<tag>_m*, oobev_<tag>_m*),
and a second, independent sampling draw (<tag>_direct_r2, <tag>_cand_k*_r2) used by the Transferable Oracle.
Draw 2 was run only for the queries an arm answered correctly in draw 1 ("lean retest"), which is all the
Transferable Oracle needs; SmolLM3's 50% rung was re-run in full.
"""
from statistics import mean, median

from .. import bank
from ..selection import (macro, arm_hits, conf_switch, margin, crossfit, vote, oracle_query, transferable,
                         independence_null, conf)
from .table5 import PAIRS

# (row label in the paper, rung tag) in training order
OLMO = [("stage-1, 5%", "ol_s05"), ("stage-1, 15%", "ol_s15"), ("stage-1, 25%", "ol_s1a"), ("stage-1, 50%", "ol_s1b"),
        ("stage-1, 100%", "ol_s1c"), ("base", "ol_base"), ("SFT", "ol_sft"), ("DPO", "ol_dpo"), ("RLVR (Instruct)", "ol_rlvr")]
SMOL = [("stage-1, 5%", "smollm3_s05"), ("stage-1, 15%", "smollm3_s15"), ("stage-1, 25%", "smollm3_s25"),
        ("stage-1, 50%", "smollm3_s50"), ("stage 3r", "smollm3_s100"), ("baser", "smollm3_base"),
        ("SFT", "smollm3_sft"), ("APO soup", "smollm3_apo"), ("final (Instruct)", "smollm3_final")]
APERTUS = [(r, f"apertus_{r}") for r in ("s05", "s15", "s25", "s50", "s100", "base", "sft", "final")]
DEPTH = {"ol": 32, "smollm3": 36, "apertus": 32}   # layers per model family (tag prefix)


def rung(tag):
    """Every Table 8/9 column for one checkpoint. Returns {column: value}; Vote15/sVote15/Δvote only where the
    bagged members exist, transf./luck/transf. - Direct only where draw 2 exists."""
    direct = bank.arm(f"{tag}_direct")
    cands = [bank.arm(f"{tag}_cand_k{k}") for k in range(10)]   # cands[0] = the search's best = "Program"
    S = bank.searches(f"{tag}_mcts")
    gold = {q: r["gt"] for q, r in direct.items()}
    two = {"direct": direct, "pp": cands[0]}         # ConfSwitch / Margin between Direct and Program only
    D = DEPTH[tag.split("_")[0]]                     # "ol_base" -> "ol"
    out = {
        "Direct": macro(arm_hits(direct)),
        "Program": macro(arm_hits(cands[0])),
        # weight of candidate k = its mean per-demonstration fitness; soft=1.0: a missing confidence counts as 1
        "sVote10": macro(vote(cands, gold, lambda s, k: mean(S[s]["top"][k]["p_gold_items"]), soft=1.0)),
        "ConfSwitch": macro(conf_switch(two)),
        "Margin": crossfit(lambda t: margin(two, "direct", ["pp"], t))[0],   # [0]: out-of-fold accuracy
        "conf.": median(conf(r) for r in direct.values()),                 # median Eq. 2 confidence of Direct
        "identity": sum(j["top"][0]["path"] == list(range(D)) for j in S.values()),   # search top-1 = standard pass
        # hindsight oracle over 11 arms (Direct + 10 candidates), keyed a0..a10
        "hinds.": macro(oracle_query({f"a{k}": a for k, a in enumerate([direct] + cands)})),
        "null": independence_null([direct] + cands),
    }
    if bank.exists(f"bagarm_{tag}_m14"):             # last of the 15 members: the bagged run exists for this rung
        members = [bank.arm(f"bagarm_{tag}_m{k}") for k in range(15)]
        w = bank.held_pair_weights(f"oobev_{tag}_m{{m}}", PAIRS)   # {subject: {member: held-out-pair fitness}}
        weight = lambda s, k: w.get(s, {}).get(k, 0.0)            # no held-out evidence -> weight 0
        out["Vote15"] = macro(vote(members, gold, weight))
        out["sVote15"] = macro(vote(members, gold, weight, soft=0.0))   # soft=0.0: a missing confidence counts as 0
        out["Δvote"] = max(out["Vote15"], out["sVote15"]) - out["Direct"]
    if bank.exists(f"{tag}_direct_r2"):
        # draw 2 in the same arm order as draw 1: Direct, then candidates 0..9
        draw2 = [bank.arm(f"{tag}_direct_r2")] + [bank.arm(f"{tag}_cand_k{k}_r2") for k in range(10)]
        out["transf."] = macro(transferable([direct] + cands, draw2))
        out["luck"] = out["hinds."] - out["transf."]
        out["transf. - Direct"] = out["transf."] - out["Direct"]
    return out
