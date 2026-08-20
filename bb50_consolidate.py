"""Morning consolidation: 50-sample per-task CSV + aggregates from pulled shard files."""
import json, glob, math, csv, sys
from collections import defaultdict

BASE = "/tmp/bbfinal"
def load(d):
    seen, out = set(), []
    for f in glob.glob(f"{BASE}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            k = (r["id"], r["route_id"])
            if k in seen: continue
            seen.add(k); out.append(r)
    return out

arms = {"direct": "ext50_direct", "pp": "ext50_pp", "cot512": "ext50_cot512", "cot2048": "ext50_cot2048"}
acc = {a: defaultdict(lambda: [0, 0]) for a in arms}
for a, d in arms.items():
    for r in load(d):
        t = str(r["id"]).split("-test")[0]
        acc[a][t][0] += int(bool(r["correct"])); acc[a][t][1] += 1
meta = json.load(open("data/bb_multi_k10_meta.json"))
picks = {r["task"]: r["pp_pick"] for r in csv.DictReader(open("bb_multi_per_task.csv"))}
tasks = sorted(acc["direct"])
exp = {t: acc["direct"][t][1] for t in tasks}

with open("bb50_per_task.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["task", "type", "n_queries", "direct", "pp", "pp_route", "cot512",
                "cot2048", "cot2048_n"])
    for t in tasks:
        row = [t, meta.get(t, {}).get("type", ""), exp[t]]
        for a in ("direct", "pp"):
            c, n = acc[a][t]; row.append(f"{c/n:.3f}" if n else "")
        row.append(picks.get(t, ""))
        c, n = acc["cot512"][t]; row.append(f"{c/n:.3f}" if n else "")
        c, n = acc["cot2048"][t]
        row.append(f"{c/n:.3f}" if n >= exp[t] * 0.8 else (f"{c/n:.3f}*" if n else ""))
        row.append(n)
        w.writerow(row)

def agg(a, ts):
    xs = [acc[a][t] for t in ts if acc[a][t][1] > 0]
    return sum(c/n for c, n in xs) / len(xs) if xs else float("nan"), len(xs)

def sign(a, b, ts):
    w = sum(1 for t in ts if acc[a][t][1] and acc[b][t][1]
            and acc[a][t][0]/acc[a][t][1] > acc[b][t][0]/acc[b][t][1])
    l = sum(1 for t in ts if acc[a][t][1] and acc[b][t][1]
            and acc[a][t][0]/acc[a][t][1] < acc[b][t][0]/acc[b][t][1])
    n = w + l
    p = 2*min(sum(math.comb(n,i) for i in range(w,n+1)), sum(math.comb(n,i) for i in range(0,w+1)))/2**n if n else 1
    return w, l, min(p, 1)

full2048 = [t for t in tasks if acc["cot2048"][t][1] >= exp[t] * 0.8]
print(f"tasks: {len(tasks)}; cot2048 sufficiently covered: {len(full2048)}")
for a in arms:
    m, n = agg(a, tasks if a != "cot2048" else full2048)
    print(f"  {a:<8} macro acc {m:.3f}  (n={n} tasks)")
print("matched cot2048 subset comparison:")
for a in ("direct", "pp", "cot512", "cot2048"):
    m, n = agg(a, full2048)
    print(f"  {a:<8} {m:.3f} on the same {n} tasks")
for a, b in (("pp","direct"), ("pp","cot2048"), ("cot2048","direct"), ("cot512","direct")):
    ts = full2048 if "2048" in a+b else tasks
    w, l, p = sign(a, b, ts)
    print(f"  {a} vs {b}: +{w}/-{l} p={p:.3g}")
