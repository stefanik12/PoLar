"""Incremental CoT-with vs CoT-without PP routing, per pilot task.

A task reports once its fit sweep (10 items x 96 routes) and test sweep (4 queries
x 96 routes) are both complete. Route = argmax over non-full routes of mean
post-reasoning gold p_gold on the task's own demos. Dedupes on (id, route_id).
"""
import json, glob, sys
from collections import defaultdict

O = "/data/llmc-michal/out"
def load(d):
    seen, out = set(), {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            k = (r["id"], r["route_id"])
            if k not in seen:
                seen.add(k); out[k] = r
    return out

fit, test = load("bbc_fit"), load("bbc_test")
rids = sorted({rid for _, rid in fit} - {"full"})
tasks = sorted({i.split("-fit")[0] for i, _ in fit})
print(f"{'task':<32} {'CoT-full':>8} {'CoT-PP':>7} {'route':>6} {'CoT-oracle':>10}  [immediate: direct/PP]")
imm = {r["task"]: r for r in __import__("csv").DictReader(open("bb_multi_per_task.csv"))} if glob.glob("bb_multi_per_task.csv") else {}
done = 0
for t in tasks:
    fitem = [f"{t}-fit{i}-ord0" for i in range(5)]  # night2: evidence cut to 5 demos (saturation)
    titem = [f"{t}-test{j}-ord0" for j in range(4)]
    if not all((i, r) in fit for i in fitem for r in rids + ["full"]): continue
    if not all((i, r) in test for i in titem for r in rids + ["full"]): continue
    done += 1
    F = {r: sum(fit[(i, r)]["p_gold"] for i in fitem) / len(fitem) for r in rids}
    pick = max(rids, key=lambda r: F[r])
    y = lambda r: sum(test[(i, r)]["correct"] for i in titem)
    oracle = max(y(r) for r in rids)
    extra = ""
    if t in imm:
        extra = f"  [{imm[t]['full_of4']}/{imm[t]['pp_of4']}]"
    print(f"{t:<32} {y('full'):>7}/4 {y(pick):>6}/4 {pick:>6} {oracle:>9}/4{extra}")
print(f"\ncomplete tasks: {done}/12")
