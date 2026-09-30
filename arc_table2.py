"""Full Table 2 (tf5, held-out k3): Standard / CoT-256 / CoT-1024 / Program / confSwitch.
confSwitch per task = k3 of the max-confidence arm among {standard(0), CoT-256, Program};
p_chosen: recorded directly for CoT; p_gold - min(margin,0) for forced-choice arms."""
import json, glob, collections
O = "/data/llmc-michal/PP2/out"; POOL = "/data/llmc-michal/PP2/PoLar/pool_arc_oneshot.json"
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
    if not r.get("p_gold_all"): continue
    t = r["id"].rsplit("-fit", 1)[0]; ev[(t, str(r["route_id"]))].extend(r["p_gold_all"])
test = {}
for r in load("arc_test60"):
    test[(r["id"], str(r["route_id"]))] = {"c": bool(r.get("correct")),
        "pg": r.get("p_gold_all") or [], "mg": r.get("margin_all") or []}
def load_cot(d):
    return {r["id"]: {"c": bool(r.get("correct")), "pch": r.get("p_chosen_all") or []} for r in load(d)}
cot256, cot1024 = load_cot("arc_cotfull_b256"), load_cot("arc_cotfull_b1024")
tasks = sorted({t for (t, rr) in test if rr == "full"})
tasks = [t for t in tasks if (t, "full") in test and all((t, r) in test for r in progs)
         and all(ev.get((t, r)) for r in progs) and t in cot256]
N = len(tasks)
if N == 0: import sys; sys.exit("no complete tasks")
def sel(t): return max(progs, key=lambda r: sum(ev[(t, r)]) / len(ev[(t, r)]))
def mean(x): return sum(x) / len(x) if x else 0.0
def pchosen_fc(d): return [pg - min(mg, 0.0) for pg, mg in zip(d["pg"], d["mg"])]
def arms(t):
    return [("std", mean(pchosen_fc(test[(t, "full")])), test[(t, "full")]["c"]),
            ("cot", mean(cot256[t]["pch"]), cot256[t]["c"]),
            ("prog", mean(pchosen_fc(test[(t, sel(t))])), test[(t, sel(t))]["c"])]
std = sum(test[(t, "full")]["c"] for t in tasks) / N
prog = sum(test[(t, sel(t))]["c"] for t in tasks) / N
c256 = sum(cot256[t]["c"] for t in tasks) / N
have1024 = all(t in cot1024 for t in tasks)
c1024 = sum(cot1024[t]["c"] for t in tasks) / N if have1024 else float("nan")
cs = sum(max(arms(t), key=lambda a: a[1])[2] for t in tasks) / N
pk = collections.Counter(max(arms(t), key=lambda a: a[1])[0] for t in tasks)
print(f"=== ARC-1 60-task Table 2 (tf5, held-out k=3) | N={N}/60 ===")
print(f"  Standard (full)                 {std:.3f}")
print(f"  CoT-256 (full)                  {c256:.3f}")
print(f"  CoT-1024 (full)                 {c1024:.3f}" + ("" if have1024 else "  [b1024 incomplete]"))
print(f"  Program (per-task)              {prog:.3f}")
print(f"  confSwitch{{std,CoT256,Program}} {cs:.3f}   arm picks={dict(pk)}")
