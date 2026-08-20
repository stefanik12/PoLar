"""PP accuracy vs number of demo-evidence measurements k (subsampled from the logs).

For each k, selection uses a random size-k subset of the 10 stored leave-one-demo-out
evidence values per (task, route) — same subset across routes within a task — and the
chosen route is scored on the unchanged test items. Derangement null at each k shows
where target-specific signal emerges. Fitting cost is linear in k, so this curve is
also the budget curve.
"""
import argparse, json, random, statistics
from collections import defaultdict
from arc_select_experiments import load_rows

ap = argparse.ArgumentParser()
ap.add_argument("--prep_fit", required=True)
ap.add_argument("--prep_test", required=True)
ap.add_argument("--fit_dir", required=True)
ap.add_argument("--test_dir", required=True)
ap.add_argument("--pool", default="pool_arc_oneshot.json")
ap.add_argument("--n_fit", type=int, default=10)
ap.add_argument("--n_test", type=int, default=4)
ap.add_argument("--ks", default="1,2,3,5,7,10")
ap.add_argument("--draws", type=int, default=40)
a = ap.parse_args()

pool = json.load(open(a.pool))
rids = sorted(str(r["id"]) for r in pool if str(r["id"]) != "full")
rall = rids + ["full"]
meta = {}
for path in (a.prep_fit, a.prep_test):
    for line in open(path):
        r = json.loads(line)
        meta[r["id"]] = (r["pid"], r["role"])
Fi, testv = {}, defaultdict(list)
for r in load_rows(a.fit_dir):
    m = meta.get(str(r["id"]))
    if m and m[1].startswith("fit") and "p_gold" in r:
        Fi[(m[0], str(r.get("route_id")), int(m[1][3:]))] = float(r["p_gold"])
for r in load_rows(a.test_dir):
    m = meta.get(str(r["id"]))
    if m and m[1] == "test" and r.get("correct") is not None:
        testv[(m[0], str(r.get("route_id")))].append(bool(r["correct"]))
pids = sorted({t for t, _, _ in Fi})
tasks = [t for t in pids
         if all((t, r, i) in Fi for r in rall for i in range(a.n_fit))
         and all(len(testv.get((t, r), [])) == a.n_test for r in rall)]
N = len(tasks)
Y = {(t, r): sum(testv[(t, r)]) for t in tasks for r in rall}
print(f"complete tasks: {N}")
print(f"{'k':>3} {'PP':>8} {'±sd':>6} {'derange':>8}   (full={sum(Y[(t,'full')] for t in tasks)/(a.n_test*N):.3f})")
for k in [int(x) for x in a.ks.split(",")]:
    accs, ders = [], []
    for d in range(a.draws if k < a.n_fit else 1):
        rng = random.Random(1000 * k + d)
        pick = {}
        for t in tasks:
            S = rng.sample(range(a.n_fit), k)
            pick[t] = max(rids, key=lambda r: sum(Fi[(t, r, i)] for i in S))
        accs.append(sum(Y[(t, pick[t])] for t in tasks) / (a.n_test * N))
        ders.append(sum(Y[(t, pick[tasks[(j + 1) % N]])] for j, t in enumerate(tasks)) / (a.n_test * N))
    print(f"{k:>3} {statistics.mean(accs):>8.3f} {statistics.pstdev(accs) if len(accs)>1 else 0:>6.3f} {statistics.mean(ders):>8.3f}")
