"""Per-task decomposition CSV for the BB all-tasks fitdemos run."""
import argparse, csv, json, statistics
from collections import defaultdict
from arc_select_experiments import load_rows

ap = argparse.ArgumentParser()
ap.add_argument("--prep_fit", default="data/bb_multi_k10_fit.jsonl")
ap.add_argument("--prep_test", default="data/bb_multi_k10_test.jsonl")
ap.add_argument("--meta", default="data/bb_multi_k10_meta.json")
ap.add_argument("--fit_dir", required=True)
ap.add_argument("--test_dir", required=True)
ap.add_argument("--pool", default="pool_arc_oneshot.json")
ap.add_argument("--n_fit", type=int, default=10)
ap.add_argument("--n_test", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()

pool = json.load(open(a.pool))
rids = sorted(str(r["id"]) for r in pool if str(r["id"]) != "full")
rall = rids + ["full"]
tmeta = json.load(open(a.meta))
meta = {}
for path in (a.prep_fit, a.prep_test):
    for line in open(path):
        r = json.loads(line); meta[r["id"]] = (r["pid"], r["role"])
fitv, testv = defaultdict(list), defaultdict(list)
for r in load_rows(a.fit_dir):
    m = meta.get(str(r["id"]))
    if m and m[1].startswith("fit") and "p_gold" in r:
        fitv[(m[0], str(r.get("route_id")))].append(float(r["p_gold"]))
for r in load_rows(a.test_dir):
    m = meta.get(str(r["id"]))
    if m and m[1] == "test" and r.get("correct") is not None:
        testv[(m[0], str(r.get("route_id")))].append(bool(r["correct"]))
tasks = sorted(t for t in {p for p, _ in fitv} & {p for p, _ in testv}
               if all(len(fitv.get((t, r), [])) == a.n_fit for r in rall)
               and all(len(testv.get((t, r), [])) == a.n_test for r in rall))
N = len(tasks)
F = {(t, r): sum(fitv[(t, r)]) / a.n_fit for t in tasks for r in rall}
Y = {(t, r): sum(testv[(t, r)]) for t in tasks for r in rall}
Z = {}
for t in tasks:
    vals = [F[(t, r)] for r in rall]; mu = sum(vals) / len(vals)
    sd = statistics.pstdev(vals) or 1e-9
    for r in rall: Z[(t, r)] = (F[(t, r)] - mu) / sd
ztot = {r: sum(Z[(t, r)] for t in tasks) for r in rall}
with open(a.out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["task", "type", "keywords", "full_of4", "const_pick", "const_of4",
                "pp_pick", "pp_of4", "oracle_of4", "oracle_route"])
    for t in tasks:
        ppk = max(rids, key=lambda r: F[(t, r)])
        cpk = max(rids, key=lambda r: (ztot[r] - Z[(t, r)]) / (N - 1))
        ork = max(rids, key=lambda r: Y[(t, r)])
        m = tmeta.get(t, {})
        w.writerow([t, m.get("type", ""), "|".join(m.get("keywords", [])[:4]),
                    Y[(t, "full")], cpk, Y[(t, cpk)], ppk, Y[(t, ppk)],
                    max(Y[(t, r)] for r in rids), ork])
print(f"{N} tasks -> {a.out}")
