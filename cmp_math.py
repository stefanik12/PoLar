"""Demo-fitted program selection on math (cmp.py ported to the GSM fitdemos items).

Per target: F[(t,r)] = mean teacher-forced gold p_gold over the 6 fit rows (3
leave-one-demo-out items x 2 demo orders); Y[(t,r)] = #correct over the 2 test rows.
Policies (scored out of 2 per target):

  FULL      identity path on the few-shot test items
  PP        per-problem argmax_r F(t,r), candidates exclude 'full' (ARC-faithful)
  PP+full   same with 'full' competing as a candidate (the honest math variant --
            on math the global prior says full depth wins)
  CONST     best fixed route by a leave-one-target-out prior on per-target
            z-scored F (continuous analogue of cmp.py's pass2 prior)
  DERANGE   PP where target i is routed by target i+1's fit evidence -- the null
            that kills "argmax noise / global prior detection" explanations
  + cross-fitted best fixed on test labels, random-route expectation, pool oracle,
    sign tests, distinct-routes count, PP/CONST agreement, and the mechanism check
    Spearman over routes of (demo-fit F, test accuracy) -- ARC's analogue was 0.971.

  python cmp_math.py --prep_fit data/math_fitdemos_gsm1k_fit.jsonl \
      --prep_test data/math_fitdemos_gsm1k_test.jsonl \
      --fit_dir ~/polar_out/math_fitdemos_gsm1k_fit \
      --test_dir ~/polar_out/math_fitdemos_gsm1k_test \
      --zeroshot_dir ~/polar_out/math_zeroshot_gsm1k
"""
import argparse, json, math, random, statistics, sys
from collections import Counter, defaultdict

from arc_select_experiments import load_rows


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep_fit", required=True)
    ap.add_argument("--prep_test", required=True)
    ap.add_argument("--fit_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--zeroshot_dir", default=None)
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--n_fit", type=int, default=6, help="expected fit rows/target")
    ap.add_argument("--n_test", type=int, default=2, help="expected test rows/target")
    args = ap.parse_args(argv)

    pool = json.load(open(args.pool))
    rids = [str(r["id"]) for r in pool if str(r["id"]) != "full"]
    rall = rids + ["full"]

    meta = {}
    for path in (args.prep_fit, args.prep_test):
        for line in open(path):
            r = json.loads(line)
            meta[r["id"]] = (r["pid"], r["role"])

    fitv = defaultdict(list)   # (pid, rid) -> [p_gold ...]
    for r in load_rows(args.fit_dir):
        m = meta.get(str(r["id"]))
        if m and m[1].startswith("fit") and "p_gold" in r:
            fitv[(m[0], str(r.get("route_id")))].append(float(r["p_gold"]))
    testv = defaultdict(list)  # (pid, rid) -> [correct ...]
    for r in load_rows(args.test_dir):
        m = meta.get(str(r["id"]))
        if m and m[1] == "test" and r.get("correct") is not None:
            testv[(m[0], str(r.get("route_id")))].append(bool(r["correct"]))

    pids = sorted({p for p, _ in fitv} & {p for p, _ in testv})
    tasks = [t for t in pids
             if all(len(fitv.get((t, r), [])) == args.n_fit for r in rall)
             and all(len(testv.get((t, r), [])) == args.n_test for r in rall)]
    N = len(tasks)
    print(f"complete targets: {N} of {len(pids)} seen "
          f"(need {args.n_fit} fit rows + {args.n_test} test rows for all "
          f"{len(rall)} routes)\n")
    if N < 3:
        sys.exit("not enough complete targets")

    F = {(t, r): sum(fitv[(t, r)]) / len(fitv[(t, r)]) for t in tasks for r in rall}
    Y = {(t, r): sum(testv[(t, r)]) for t in tasks for r in rall}

    # per-target z-score across routes, so the CONST prior aggregates comparable
    # numbers over targets whose golds differ in length/difficulty
    Z = {}
    for t in tasks:
        vals = [F[(t, r)] for r in rall]
        mu = sum(vals) / len(vals)
        sd = statistics.pstdev(vals) or 1e-9
        for r in rall:
            Z[(t, r)] = (F[(t, r)] - mu) / sd
    ztot = {r: sum(Z[(t, r)] for t in tasks) for r in rall}
    prior = lambda t, r: (ztot[r] - Z[(t, r)]) / (N - 1)

    pick_pp = {t: max(sorted(rids), key=lambda r: F[(t, r)]) for t in tasks}
    pick_ppf = {t: max(sorted(rall), key=lambda r: F[(t, r)]) for t in tasks}
    pick_const = {t: max(sorted(rids), key=lambda r: prior(t, r)) for t in tasks}

    FULL = {t: Y[(t, "full")] for t in tasks}
    PP = {t: Y[(t, pick_pp[t])] for t in tasks}
    PPF = {t: Y[(t, pick_ppf[t])] for t in tasks}
    CONST = {t: Y[(t, pick_const[t])] for t in tasks}
    DERANGE = {t: Y[(t, max(sorted(rids), key=lambda r: F[(tasks[(i + 1) % N], r)]))]
               for i, t in enumerate(tasks)}
    RANDOM = sum(Y[(t, r)] for t in tasks for r in rids) / (len(rids) * args.n_test * N)
    ORACLE = sum(max(Y[(t, r)] for r in rids) for t in tasks) / (args.n_test * N)
    ORACLEF = sum(max(Y[(t, r)] for r in rall) for t in tasks) / (args.n_test * N)

    acc = lambda d: sum(d.values()) / (args.n_test * N)
    print(f"Same {N} targets, {len(rids)} candidate routes (+full)\n")
    print("   full depth (few-shot)                          %.3f" % acc(FULL))
    if args.zeroshot_dir:
        zs = defaultdict(list)
        for r in load_rows(args.zeroshot_dir):
            if str(r["id"]) in set(tasks) and r.get("correct") is not None:
                zs[str(r.get("route_id"))].append(bool(r["correct"]))
        if zs.get("full"):
            print("   full depth (zero-shot, same targets)           %.3f"
                  % (sum(zs["full"]) / len(zs["full"])))
    print("   BEST FIXED route (leave-one-out demo prior)    %.3f" % acc(CONST))
    print("   PER-PROBLEM, own demos, routes only            %.3f" % acc(PP))
    print("   PER-PROBLEM, own demos, full competing         %.3f" % acc(PPF))
    print("   DERANGEMENT null (next target's evidence)      %.3f" % acc(DERANGE))
    print("   random route (expectation)                     %.3f" % RANDOM)
    # cross-fitted best fixed on test labels (choose on half, score on the other)
    rng = random.Random(0)
    cf = []
    for _ in range(200):
        ts = tasks[:]
        rng.shuffle(ts)
        h = len(ts) // 2
        for tr, te in ((ts[:h], ts[h:]), (ts[h:], ts[:h])):
            b = max(rids, key=lambda r: sum(Y[(t, r)] for t in tr))
            cf.append(sum(Y[(t, b)] for t in te) / (args.n_test * len(te)))
    print("   BEST FIXED, cross-fitted on test labels        %.3f" % (sum(cf) / len(cf)))
    print("   pool ORACLE, routes only                       %.3f" % ORACLE)
    print("   pool ORACLE incl full                          %.3f" % ORACLEF)
    print()

    def sign(a, b, na, nb):
        w = sum(1 for t in tasks if a[t] > b[t])
        l = sum(1 for t in tasks if a[t] < b[t])
        n = w + l
        p = 1.0
        if n:
            p = 2 * min(sum(math.comb(n, i) for i in range(w, n + 1)),
                        sum(math.comb(n, i) for i in range(0, w + 1))) / 2 ** n
        print("   %-28s vs %-26s better %3d / worse %3d / net %+4d  p=%.3g"
              % (na, nb, w, l, w - l, min(p, 1.0)))

    sign(PP, CONST, "per-problem (own demos)", "best fixed route")
    sign(PP, FULL, "per-problem (own demos)", "full depth")
    sign(PPF, FULL, "per-problem (full competing)", "full depth")
    sign(CONST, FULL, "best fixed route", "full depth")
    sign(PP, DERANGE, "per-problem (own demos)", "derangement null")

    same = sum(1 for t in tasks if pick_pp[t] == pick_const[t])
    print("\n   PP and CONST choose the SAME route on %d/%d targets (%.0f%%)"
          % (same, N, 100 * same / N))
    c = Counter(pick_pp[t] for t in tasks)
    print("   per-problem policy uses %d distinct routes; top: %s"
          % (len(c), c.most_common(4)))
    cf_ = Counter(pick_ppf[t] for t in tasks)
    print("   with full competing: full chosen on %d/%d targets; %d distinct routes"
          % (cf_.get("full", 0), N, len(cf_)))

    # mechanism check: does demo-fit F predict test accuracy at the ROUTE level?
    # (ARC one-shot: Spearman 0.971 -- demos reveal which route is GLOBALLY good)
    mf = [sum(F[(t, r)] for t in tasks) / N for r in rall]
    my = [sum(Y[(t, r)] for t in tasks) / (args.n_test * N) for r in rall]
    print("\n   mechanism: Spearman over %d routes (mean demo F, test acc) = %.3f"
          % (len(rall), spearman(mf, my)))
    if args.zeroshot_dir and zs:
        zr = [r for r in rall if zs.get(r)]
        za = [sum(zs[r]) / len(zs[r]) for r in zr]
        fa = [sum(Y[(t, r)] for t in tasks) / (args.n_test * N) for r in zr]
        print("   few-shot vs zero-shot route ranking: Spearman over %d routes = %.3f"
              % (len(zr), spearman(za, fa)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
