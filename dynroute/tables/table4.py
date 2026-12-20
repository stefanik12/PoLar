"""Table 4 (§5.1, Appendix G): do unsuccessful programs leave the distribution the following layers expect?

    python -m dynroute.tables.table4          (needs numpy; see the README for running on llmc-gpu-2)

DeepSeek-R1-Distill-Qwen-7B, MATH training problems from its DART-Math search pools. Per problem one correct
and one wrong program that both contain a cycle and have identical total and repeated layer passes
(419 pairs). Each program's final state (input to the final norm and head) is scored against the cloud
of the same problems' standard-pass final states.
Columns: median distance of the wrong / correct programs, paired median of wrong - correct with a 95%
bootstrap CI, share of pairs where the wrong program is further, AUC of wrong vs correct (unpaired).

As it ran (bank t4_finals.npz = reports/gsm/ood_matched/ds_finals.npz, t4_pairs = ds_matched_pairs.json):
- the "final state" is the output of the LAST EXECUTED layer: 36 correct / 33 wrong programs skip layer 27
  and end at layer 23-26; 366/419 programs on each side also skip layers (matched only on pass counts);
- cosine distance is to the reference mean in the full 3,584-dim space; only Mahalanobis uses the
  256-dim principal subspace;
- the two control rows come from a different set: the 500 + 500 GSM8K fix/break pairs (program with vs
  without its cycle), scored at the block exit b1 against per-layer references (mine_ood_cosdot.py,
  bank t4_flip_ood); "fix 0% / break 100%" is the Mahalanobis column (cosine gives 2% / 97%).
The pair construction (analysis_extract.matched_pairs) cannot be rerun: the DART-Math pools on mdx are deleted.
"""
import gzip
import json
import os

import numpy as np

from .. import analysis as A
from ..bank import BANK
from .common import show

PAPER = {  # wrong, correct, paired Δ, CI low, CI high, wrong further, AUC
    "cosine (direction; survives the pre-norm)": [.261, .187, .069, .050, .081, .69, .654],
    "Mahalanobis (magnitude; divided out by the norm)": [13.92, 13.37, .46, -.07, 1.13, .54, .554],
    "control: cycle vs no-cycle pairs, break further": [None, None, None, None, None, 1.0, None],
    "control: cycle vs no-cycle pairs, fix further": [None, None, None, None, None, 0.0, None],
    "control: cycle-on states, not count-matched": [None, None, None, None, None, None, .52],
}
COLS = ["wrong", "correct", "Δ", "CI lo", "CI hi", "wrong further", "AUC"]


def compute():
    """Returns (rows for `show`: [(label, {column: value})], the fix/break control rows for the printed footnote)."""
    # final states: correct / wrong (one row per pair, in pair order) and ref (the standard-pass cloud)
    z = np.load(f"{BANK}/t4_finals.npz", allow_pickle=True)
    pairs = json.load(gzip.open(f"{BANK}/t4_pairs.json.gz", "rt"))
    assert list(z["pids"]) == [p["pid"] for p in pairs]   # state rows are aligned with the stored pairs
    ood = A.ood_pairs(*(z[k].astype(np.float32) for k in ("correct", "wrong", "ref")))   # {metric: statistics}
    rows = []
    for name, label in (("cosine", "cosine (direction; survives the pre-norm)"),
                        ("Mahalanobis", "Mahalanobis (magnitude; divided out by the norm)")):
        o = ood[name]
        # *o["ci"] unpacks (CI low, CI high) into the two CI columns
        rows.append((label, dict(zip(COLS, [o["wrong"], o["correct"], o["delta"], *o["ci"], o["further"], o["auc"]]))))
    # control set: GSM8K fix/break pairs with the stored OOD scores of the looped and unlooped state
    flips = json.load(gzip.open(f"{BANK}/t4_flip_ood.json.gz", "rt"))
    share = A.loop_presence_shares(flips, "maha")        # {"break"|"fix": share where the unsuccessful one is further}
    rows.append(("control: cycle vs no-cycle pairs, break further", {"wrong further": share["break"]}))
    rows.append(("control: cycle vs no-cycle pairs, fix further", {"wrong further": share["fix"]}))
    rows.append(("control: cycle-on states, not count-matched", {"AUC": A.unmatched_loop_auc(flips, "maha")}))
    return rows, flips


if __name__ == "__main__":
    rows, flips = compute()
    show("Table 4: distance of the program's final state to the standard-pass cloud (419 matched pairs)",
         COLS, rows, PAPER, tol=.005)        # .005: the paper prints shares in whole percent and some CIs to 2 decimals
    cos = A.loop_presence_shares(flips, "cos_mean")
    print(f"   controls use GSM8K fix/break pairs at the block exit (not the DART-Math pairs); paper's 0%/100% are "
          f"Mahalanobis, cosine gives fix {cos['fix']:.0%} / break {cos['break']:.0%}; "
          f"unmatched cosine AUC {A.unmatched_loop_auc(flips, 'cos_mean'):.3f}")
