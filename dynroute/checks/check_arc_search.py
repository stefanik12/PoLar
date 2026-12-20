"""Check: the ARC program pool is reproduced from the banked training-split searches. CPU only, no model.

    python -m dynroute.checks.check_arc_search      (from the repository root)
1. dynroute.search.MCTS with the ARC settings of arc.search_task proposes exactly the programs, in exactly
   the order, that the original search evaluated on each of the 262 training tasks (rewards replayed from the
   banked correctness flags: correct - .2 x len/28).
2. arc.discovered == routes_arc.json, arc.pool == pool_arc_oneshot.json.
3. arc.verify_sample re-selects exactly the 857 programs the held-out-ordering control re-scored.
"""
import random

from dynroute import arc, bank
from dynroute.search import MCTS


def searches():
    """[(task id, [(path, correct), ...] in evaluation order)] in the search's task order."""
    s = bank.searches("arc_mcts_arc_mc")
    # banked evaluated records are (path, _, correct) triples; the middle field is not used here
    return [(pid, [(p, c) for p, _, c in v["evaluated"]]) for pid, v in s.items()]


if __name__ == "__main__":
    S = searches()
    # task order of arc1-train-mc.jsonl (its line index seeds the search); task id -> its record
    order, by_id = [r["id"] for r in bank.rows("arc_bed_train")], dict(S)
    same = 0
    for i, pid in enumerate(order):
        rec = by_id[pid]
        # replayed reward of every program the original evaluated: correct - .2 x len/28 (arc.search_task)
        R = {tuple(p): (1.0 if c else 0.0) - .2 * (len(p) / arc.D) for p, c in rec}
        # a program the original never evaluated gets -9.0 (and makes the sequences differ)
        m = MCTS(arc.D, lambda p: (R.get(tuple(p), -9.0), {}), rollouts=150, p_skip=.12, p_loop=.08, max_r=2,
                 explore_eps=.1, seed=random.Random(42 + i))
        m.run()
        same += [e["path"] for e in m.evaluated] == [p for p, _ in rec]   # same programs in the same order
    print(f"search replay: identical program sequence on {same}/{len(order)} training tasks")
    found = arc.discovered([ev for _, ev in S])
    stored = bank.searches("arc_routes_arc")
    print(f"discovered == routes_arc.json: {found == stored} ({len(found)} routes)")
    p, sp = arc.pool(found), bank.searches("arc_pool_arc_oneshot")
    # compared on (id, type, path); the counts split the pool by id prefix (M = motif, A = searched)
    print(f"pool == pool_arc_oneshot.json: {[(r['id'], r['type'], r['path']) for r in p] == [(r['id'], r['type'], r['path']) for r in sp]}"
          f" ({len(p)} routes: {sum(r['id'][0] == 'M' for r in p)} motif + {sum(r['id'][0] == 'A' for r in p)} searched + full)")
    todo = [(pid, g, path) for pid, g, path in arc.verify_sample(S)]
    ran = [(r["id"], r["group"], r["path"]) for r in bank.searches("arc_verify")]   # what was actually re-scored
    print(f"verify sample == the programs verify_arc_programs.py re-scored: {sorted(map(str, todo)) == sorted(map(str, ran))} "
          f"({len(todo)} programs; same order: {todo == ran})")
