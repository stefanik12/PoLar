"""Permutation-upsampled selection: same 10 labels, 50 evidence measurements
(10 LOO + 40 permuted-context variants). Emits rank maps for decode passes.
Variants: 'up' = all 50 msmts; 'up9' = only size-9 contexts (30 msmts, format-matched).
"""
import json, glob
from collections import defaultdict
O = "/data/llmc-michal/out"
pool96 = {str(r["id"]) for r in json.load(open("pool_arc_oneshot.json"))} - {"full"}
tasks = open("data/mcts_tasks.txt").read().split()

def load(d):
    seen, out = set(), defaultdict(dict)
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if "p_gold" not in r: continue
            k = (r["id"], r["route_id"])
            if k in seen: continue
            seen.add(k)
            out[r["id"]][str(r["route_id"])] = float(r["p_gold"])
    return out

fit10, up = load("bb_multi_fit"), load("bb_upfit_ev")
upmeta = {json.loads(l)["id"]: json.loads(l)["ctx_size"] for l in open("data/bb_upfit.jsonl")}
mcts_items = {}
for f in sorted(glob.glob(f"{O}/bbm_mcts/mcts_*.json")):
    d = json.load(open(f))
    mcts_items[d["task"]] = {f"X_{d['task'][:16]}_{i}": c.get("p_gold_items", [])
                             for i, c in enumerate(d["top"])}

maps = {"up": defaultdict(dict), "up9": defaultdict(dict)}
for t in tasks:
    fit_ids = [f"{t}-fit{i}-ord0" for i in range(10)]
    uids = [i for i in up if i.startswith(f"{t}-ufit")]
    uids9 = [i for i in uids if upmeta.get(i, 0) == 9]
    scores = {"up": {}, "up9": {}}
    for rid in pool96 | set(mcts_items.get(t, {})):
        if rid in mcts_items.get(t, {}) and mcts_items[t][rid]:
            v10 = mcts_items[t][rid]
        else:
            v10 = [fit10[i][rid] for i in fit_ids if rid in fit10.get(i, {})]
        vu = [up[i][rid] for i in uids if rid in up.get(i, {})]
        vu9 = [up[i][rid] for i in uids9 if rid in up.get(i, {})]
        if len(v10) < 10 or len(vu) < len(uids): continue
        scores["up"][rid] = (sum(v10) + sum(vu)) / (len(v10) + len(vu))
        scores["up9"][rid] = (sum(v10) + sum(vu9)) / (len(v10) + len(vu9))
    for key in ("up", "up9"):
        order = sorted(scores[key], key=lambda r: -scores[key][r])
        for rank, r in enumerate(order[:5]):
            maps[key][rank][t] = r
    print(t, "up-top3:", [(r, round(scores['up'][r], 3)) for r in sorted(scores['up'], key=lambda r: -scores['up'][r])[:3]])
for key in ("up", "up9"):
    for rank in range(5):
        json.dump(maps[key][rank], open(f"data/{key}_rank{rank}.json", "w"))
print("maps written")
