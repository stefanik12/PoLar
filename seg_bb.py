"""Per-function segment analysis for the BIG-bench list_functions fitdemos run.

Which segments of functions does per-problem program selection (PP: argmax of own-demo
teacher-forced evidence) improve over direct full-depth prediction? Also answers the
recurrence-affinity question: does ANY fixed route beat full depth here (ARC-like) or
none (math-like)?

Writes a per-function JSON table for deeper digging and prints the segment summary.
"""
import argparse, json, math, random
from collections import Counter, defaultdict

from arc_select_experiments import load_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep_fit", default="data/bb_fitdemos_lf_k10_fit.jsonl")
    ap.add_argument("--prep_test", default="data/bb_fitdemos_lf_k10_test.jsonl")
    ap.add_argument("--fit_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--descriptions", default="data/lf_descriptions.json")
    ap.add_argument("--n_fit", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=4)
    ap.add_argument("--out", default="bb_lf_segments.json")
    args = ap.parse_args(argv)

    pool = json.load(open(args.pool))
    rids = sorted(str(r["id"]) for r in pool if str(r["id"]) != "full")
    desc = json.load(open(args.descriptions)) if args.descriptions else {}

    meta = {}
    for path in (args.prep_fit, args.prep_test):
        for line in open(path):
            r = json.loads(line)
            meta[r["id"]] = (r["pid"], r["role"])
    gold_len = {}
    for line in open(args.prep_test):
        r = json.loads(line)
        gold_len[r["pid"]] = max(gold_len.get(r["pid"], 0), len(r["answer"]))

    fitv, testv = defaultdict(list), defaultdict(list)
    for r in load_rows(args.fit_dir):
        m = meta.get(str(r["id"]))
        if m and m[1].startswith("fit") and "p_gold" in r:
            fitv[(m[0], str(r.get("route_id")))].append(float(r["p_gold"]))
    for r in load_rows(args.test_dir):
        m = meta.get(str(r["id"]))
        if m and m[1] == "test" and r.get("correct") is not None:
            testv[(m[0], str(r.get("route_id")))].append(bool(r["correct"]))

    rall = rids + ["full"]
    pids = sorted({p for p, _ in fitv} & {p for p, _ in testv})
    tasks = [t for t in pids
             if all(len(fitv.get((t, r), [])) == args.n_fit for r in rall)
             and all(len(testv.get((t, r), [])) == args.n_test for r in rall)]
    N = len(tasks)
    print(f"complete functions: {N} of {len(pids)} seen")
    F = {(t, r): sum(fitv[(t, r)]) / args.n_fit for t in tasks for r in rall}
    Y = {(t, r): sum(testv[(t, r)]) for t in tasks for r in rall}

    pick_pp = {t: max(rids, key=lambda r: F[(t, r)]) for t in tasks}
    # cross-fitted best fixed route (on test labels, half splits) + in-sample best
    rng = random.Random(0)
    cf = []
    for _ in range(200):
        ts = tasks[:]
        rng.shuffle(ts)
        h = len(ts) // 2
        for tr, te in ((ts[:h], ts[h:]), (ts[h:], ts[:h])):
            b = max(rids, key=lambda r: sum(Y[(t, r)] for t in tr))
            cf.append(sum(Y[(t, b)] for t in te) / (args.n_test * len(te)))
    best_fixed = max(rids, key=lambda r: sum(Y[(t, r)] for t in tasks))
    route_acc = {r: sum(Y[(t, r)] for t in tasks) / (args.n_test * N) for r in rall}
    top_routes = sorted(rids, key=lambda r: -route_acc[r])[:8]

    acc = lambda pol: sum(pol.values()) / (args.n_test * N)
    FULL = {t: Y[(t, "full")] for t in tasks}
    PP = {t: Y[(t, pick_pp[t])] for t in tasks}
    DER = {t: Y[(t, pick_pp[tasks[(i + 1) % N]])] for i, t in enumerate(tasks)}
    ORACLE = {t: max(Y[(t, r)] for r in rids) for t in tasks}
    print(f"\n   full depth              {acc(FULL):.3f}")
    print(f"   PP (own demos)          {acc(PP):.3f}")
    print(f"   derangement null        {acc(DER):.3f}")
    print(f"   best fixed cross-fitted {sum(cf)/len(cf):.3f}")
    print(f"   pool oracle             {acc(ORACLE):.3f}")
    print(f"   top fixed routes: "
          f"{[(r, round(route_acc[r],3)) for r in top_routes]}  full={route_acc['full']:.3f}")
    routes_beating_full = [r for r in rids if route_acc[r] > route_acc["full"]]
    print(f"   routes beating full: {len(routes_beating_full)}/{len(rids)}")

    def sign(a, b, ts):
        w = sum(1 for t in ts if a[t] > b[t])
        l = sum(1 for t in ts if a[t] < b[t])
        n = w + l
        p = 1.0
        if n:
            p = 2 * min(sum(math.comb(n, i) for i in range(w, n + 1)),
                        sum(math.comb(n, i) for i in range(0, w + 1))) / 2 ** n
        return w, l, min(p, 1.0)

    # ---- segments ---------------------------------------------------------------
    def seg_report(name, groups):
        print(f"\n   segment: {name}")
        for label, ts in groups:
            if not ts:
                continue
            fa = sum(FULL[t] for t in ts) / (args.n_test * len(ts))
            pa = sum(PP[t] for t in ts) / (args.n_test * len(ts))
            oa = sum(ORACLE[t] for t in ts) / (args.n_test * len(ts))
            w, l, p = sign(PP, FULL, ts)
            print(f"     {label:<24} n={len(ts):3d}  full {fa:.3f}  PP {pa:.3f}  "
                  f"oracle {oa:.3f}  PPvsFULL +{w}/-{l} p={p:.3g}")

    strata = [("full 0/4 (misses)", [t for t in tasks if FULL[t] == 0]),
              ("full 1-3/4 (partial)", [t for t in tasks if 0 < FULL[t] < args.n_test]),
              ("full 4/4 (solved)", [t for t in tasks if FULL[t] == args.n_test])]
    seg_report("full-depth strata", strata)
    lens = [("gold <=6 chars", [t for t in tasks if gold_len.get(t, 0) <= 6]),
            ("gold 7-19 chars", [t for t in tasks if 6 < gold_len.get(t, 0) < 20]),
            ("gold >=20 chars", [t for t in tasks if gold_len.get(t, 0) >= 20])]
    seg_report("max gold length", lens)

    # functions where PP strictly improves over full — the requested segment list
    winners = sorted((t for t in tasks if PP[t] > FULL[t]),
                     key=lambda t: -(PP[t] - FULL[t]))
    print(f"\n   functions where PP > full: {len(winners)}; "
          f"where PP < full: {sum(1 for t in tasks if PP[t] < FULL[t])}")
    for t in winners[:12]:
        d = desc.get(t, "")
        d = d.split('The target function is')[-1].strip(' ."') if "target function" in d else d[:60]
        print(f"     {t}: full {FULL[t]}/4 -> PP {PP[t]}/4 via {pick_pp[t]:<5} | {d[:70]}")

    table = {t: {"full": FULL[t], "pp": PP[t], "oracle": ORACLE[t],
                 "pick": pick_pp[t], "gold_len": gold_len.get(t, 0),
                 "desc": desc.get(t, "")} for t in tasks}
    json.dump({"route_acc": route_acc, "functions": table, "best_fixed": best_fixed},
              open(args.out, "w"))
    print(f"\n   per-function table -> {args.out}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
