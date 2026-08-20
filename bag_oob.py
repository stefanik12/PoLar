"""Bagged-ensemble assembly: collect the 150 config winners, dedup, compute
out-of-bag weights from the winners-pool evidence job, emit OOB-ordered rank maps."""
import argparse, json, glob
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["pool", "maps"])
a = ap.parse_args()
O = "/data/llmc-michal/out"
configs = json.load(open("data/bag_configs.json"))

winners = {}   # (task, config) -> path tuple
for f in glob.glob(f"{O}/bbm_bag/mcts_*.json"):
    d = json.load(open(f))
    base = f.split("mcts_")[-1][:-5]
    t, c = base.rsplit("_c", 1)
    winners[(t, "c" + c)] = tuple(d["top"][0]["path"])

if a.stage == "pool":
    pool, index, seen = [{"id": "full", "type": "full", "path": list(range(28))}], {}, {}
    for (t, c), p in sorted(winners.items()):
        if p not in seen:
            rid = f"B{len(pool):03d}"
            seen[p] = rid
            pool.append({"id": rid, "type": "bag", "path": list(p)})
        index[f"{t}::{c}"] = seen[p]
    json.dump(pool, open("pool_bag.json", "w"))
    json.dump(index, open("data/bag_winner_index.json", "w"))
    tasks = sorted({t for t, _ in winners})
    for t in tasks:
        u = len({winners[(t, f'c{i}')] for i in range(15) if (t, f'c{i}') in winners})
        print(f"{t:<26} unique winners: {u}/15")
    print(f"pool_bag: {len(pool)} routes ({len(seen)} unique winners)")
else:
    idx = json.load(open("data/bag_winner_index.json"))
    ev, seen = defaultdict(dict), set()
    for f in glob.glob(f"{O}/bag_oob_ev/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            k = (r["id"], r["route_id"])
            if k in seen or "p_gold" not in r: continue
            seen.add(k)
            ev[r["id"]][str(r["route_id"])] = float(r["p_gold"])
    tasks = sorted({k.split("::")[0] for k in idx})
    maps, weights = defaultdict(dict), defaultdict(dict)
    for t in tasks:
        all_items = set()
        for k2, cfg in configs.items():
            if k2.startswith(t + "::"):
                all_items |= set(cfg)
        members = []
        for c in range(15):
            key = f"{t}::c{c}"
            if key not in idx: continue
            rid = idx[key]
            oob_items = sorted(all_items - set(configs[key]))
            vals = [ev[i][rid] for i in oob_items if rid in ev.get(i, {})]
            if vals:
                members.append((sum(vals) / len(vals), rid))
        members.sort(reverse=True)
        seenr, ordered = set(), []
        for w, rid in members:
            if rid in seenr: continue
            seenr.add(rid); ordered.append((w, rid))
        for rank, (w, rid) in enumerate(ordered[:15]):
            maps[rank][t] = rid
            weights[t][rid] = round(w, 6)
        print(f"{t:<26} members(dedup)={len(ordered)} top3-OOB: {[(r, round(w,3)) for w, r in ordered[:3]]}")
    n_ranks = max(maps) + 1
    for rank in range(n_ranks):
        json.dump(maps[rank], open(f"data/bag_rank{rank}.json", "w"))
    json.dump(weights, open("data/bag_oob_weights.json", "w"))
    print(f"rank maps written: {n_ranks}")
