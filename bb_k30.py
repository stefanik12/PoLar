"""k-expansion + soft-selection analysis for the 10 MCTS tasks.

Evidence sources: k10 = the 10 leave-one-demo-out fit items (pool candidates from the
bb_multi fit sweep; MCTS candidates from their search logs' per-item p_golds);
k30 adds 20 extra fit items (examples 60-79, same 10-demo context) where available.
Outputs rank maps (top-5 candidates per task by the chosen evidence) for the decode
pass, and prints the pick tables.
"""
import json, glob, sys
from collections import defaultdict

O = "/data/llmc-michal/out"
pool = json.load(open("pool_k30.json"))
by_id = {str(r["id"]): r for r in pool}
pool96 = {str(r["id"]) for r in json.load(open("pool_arc_oneshot.json"))} - {"full"}
tasks = open("mcts_tasks.txt").read().split() if False else open("data/mcts_tasks.txt").read().split() if glob.glob("data/mcts_tasks.txt") else open("mcts_tasks.txt").read().split()

def load_pg(d, roles):
    seen, out = set(), defaultdict(dict)
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if "p_gold" not in r: continue
            k = (r["id"], r["route_id"])
            if k in seen: continue
            seen.add(k)
            out[str(r["id"]).split("-")[0] if False else r["id"]][str(r["route_id"])] = float(r["p_gold"])
    return out

fit10 = load_pg("bb_multi_fit", "fit")   # id -> route -> p_gold (LOO items, pool routes)
xfit = load_pg("bb_xfit_ev", "xfit")     # id -> route -> p_gold (extra items, all 188)

mcts_items = {}   # task -> route_id -> [p_gold x10] from search logs
for f in sorted(glob.glob(f"{O}/bbm_mcts/mcts_*.json")):
    d = json.load(open(f))
    t = d["task"]
    mcts_items[t] = {}
    for rank, cand in enumerate(d["top"]):
        mcts_items[t][f"X_{t[:16]}_{rank}"] = cand.get("p_gold_items", [])

ranks = defaultdict(list)
print(f"{'task':<26}{'k':>4}  top-5 (evidence)")
for t in tasks:
    fit_ids = [f"{t}-fit{i}-ord0" for i in range(10)]
    x_ids = [i for i in xfit if i.startswith(f"{t}-xfit")]
    cands = {}
    for rid in pool96 | set(mcts_items.get(t, {})) | {"full"}:
        v10 = []
        if rid in mcts_items.get(t, {}) and mcts_items[t][rid]:
            v10 = mcts_items[t][rid]
        else:
            v10 = [fit10[i][rid] for i in fit_ids if i in fit10 and rid in fit10[i]]
        vx = [xfit[i][rid] for i in x_ids if rid in xfit.get(i, {})]
        if len(v10) < 10: continue
        if x_ids and len(vx) < len(x_ids): continue
        cands[rid] = (sum(v10) / len(v10), (sum(v10) + sum(vx)) / (len(v10) + len(vx)))
    if not cands: 
        print(f"{t:<26} MISSING"); continue
    keyi = 1 if x_ids else 0
    order = sorted((r for r in cands if r != "full"), key=lambda r: -cands[r][keyi])
    k = 10 + len(x_ids)
    tops = [(r, round(cands[r][keyi], 3)) for r in order[:5]]
    print(f"{t:<26}{k:>4}  {tops}  full={cands['full'][keyi]:.3f}")
    for rank, r in enumerate(order[:5]):
        ranks[rank].append((t, r))
for rank in range(5):
    json.dump({t: r for t, r in ranks[rank]}, open(f"data/k30_rank{rank}.json", "w"))
print("rank maps written")
