"""Table 2 aggregator: Standard(full) + Program(argmax P_gold) on the 60 train tasks,
k=3 held-out consistency + per-ordering accuracy. Keys on task=id.rsplit('-fit')[0]."""
import json, glob, sys, collections
O = "/data/llmc-michal/PP2/out"
POOL = "/data/llmc-michal/PP2/PoLar/pool_arc_oneshot.json"
def load(d):
    rows = []
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if l.strip():
                try: rows.append(json.loads(l))
                except: pass
    return rows
progs = [str(r["id"]) for r in json.load(open(POOL)) if str(r["id"]) != "full"]
ev = collections.defaultdict(list)
for r in load("arc_fit60"):
    if "p_gold_all" not in r or r["p_gold_all"] is None: continue
    task = r["id"].rsplit("-fit", 1)[0]
    ev[(task, str(r["route_id"]))].extend(r["p_gold_all"])
tc, npass, nvar = {}, {}, {}
for r in load("arc_test60"):
    t, rid = r["id"], str(r["route_id"])
    tc[(t, rid)] = bool(r.get("correct"))
    npass[(t, rid)] = r.get("n_pass") or 0; nvar[(t, rid)] = r.get("n_variants") or 0
alltasks = sorted({t for (t, rr) in tc if rr == "full"})
def complete(t):
    return (t, "full") in tc and all((t, r) in tc for r in progs) and bool(ev.get((t, "full"))) and all(ev.get((t, r)) for r in progs)
tasks = [t for t in alltasks if complete(t)]
N = len(tasks)
print(f"tasks complete (fit+test): {N}/60  (test has {len(alltasks)} full-rows)")
if N == 0: sys.exit("no complete tasks yet")
def sel(t): return max(progs, key=lambda r: sum(ev[(t, r)]) / len(ev[(t, r)]))
def po(routef):
    p = sum(npass[(t, routef(t))] for t in tasks); v = sum(nvar[(t, routef(t))] for t in tasks)
    return p / v if v else float("nan")
std = sum(tc[(t, "full")] for t in tasks) / N
prog = sum(tc[(t, sel(t))] for t in tasks) / N
orc = sum(1 for t in tasks if any(tc[(t, r)] for r in progs)) / N
fixed = {r: sum(tc[(t, r)] for t in tasks) / N for r in progs}
bestf = max(fixed, key=fixed.get)
print(f"\n=== ARC-1 60-task, k=3 held-out consistency ===")
print(f"  Standard (full depth)        k3={std:.3f}   per-ordering={po(lambda t:'full'):.3f}")
print(f"  Program (argmax P_gold)      k3={prog:.3f}   per-ordering={po(sel):.3f}")
print(f"  best fixed (hindsight, {bestf})   k3={fixed[bestf]:.3f}")
print(f"  pool oracle                  k3={orc:.3f}")
print(f"  routes chosen: {collections.Counter(sel(t) for t in tasks).most_common(6)}")
