"""Check: arc.score (prompt, scaffold, forced-choice readout, k=3 rule) reproduces stored DeepSeek records,
on CPU (no GPU): the standard pass on evaluation tasks (arm arc_std_eval177) and the cycle program M027 on
training tasks (arm arc_test60), both tf5 runs on the held-out orderings with P(gold) per ordering recorded.
CPU float32 vs the runs' GPU bfloat16, so P(gold) agrees to ~1e-2, picks exactly.

    HF_HOME=... HF_HUB_OFFLINE=1 DYNROUTE_BANK=... python -m dynroute.checks.check_arc_readout [n_tasks]
"""
import sys

import torch

from dynroute import arc, bank
from dynroute.models import load

# (banked bed, banked arm with the stored records, route id in the ARC pool)
CASES = [("arc_bed_eval", "arc_std_eval177", "full"), ("arc_bed_train", "arc_test60", "M027")]

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2   # tasks per case (default 2)
    torch.set_num_threads(32)
    model, tok = load("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", device="cpu")
    model = model.float()
    paths = {r["id"]: r["path"] for r in bank.searches("arc_pool_arc_oneshot")}   # route id -> program
    worst, same = 0.0, True                         # largest |P(gold) difference|; all pick strings equal so far
    for bed, armname, route in CASES:
        stored = {r["id"]: r for r in bank.rows(armname) if r.get("route_id") == route}   # this route's records
        items = [r for r in bank.rows(bed) if r["id"] in stored][:n]   # first n bed items with a stored record
        for it in items:
            # the records were run on the held-out orderings, with P(gold) for every ordering
            got, ref = arc.score(model, tok, it["verify_variants"], paths[route], full=True), stored[it["id"]]
            d = max(abs(a - b) for a, b in zip(got["p_gold_all"], ref["p_gold_all"]))
            worst, same = max(worst, d), same and got["answer"] == ref["answer"]
            print(f"{it['id']} {route}: picks {got['answer']} stored {ref['answer']} | P(gold) {got['p_gold_all']} "
                  f"stored {ref['p_gold_all']} | max diff {d:.4f}")
    print(f"picks identical: {same}; max |P(gold) diff| {worst:.4f}")
