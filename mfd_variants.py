"""Post-hoc selection-strategy variants + pool-size scaling for the math fitdemos run.

Everything here re-aggregates the EXISTING fit evidence (no GPU):

  PP_raw   mean over the 6 fit measurements of p_gold           (the reported policy)
  PP_soft  mean of softmax-over-routes p_gold per measurement   (route-competition
           normalization: p_r / sum_r' p_r' within each measurement)
  PP_rank  mean over measurements of the route's rank within the measurement
  PP_sum   mean of the unnormalized gold_logprob_sum

plus the exploration question: PP_raw accuracy and pool oracle as a function of the
number of candidate routes K (random subsets, 200 draws each) -- if PP falls or is
flat while the oracle climbs, more exploration widens the ceiling but the selector
cannot cash it, and extra candidates only feed the winner's curse.
"""
import argparse, json, math, random
from collections import defaultdict

from arc_select_experiments import load_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep_fit", required=True)
    ap.add_argument("--prep_test", required=True)
    ap.add_argument("--fit_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--n_test", type=int, default=2)
    args = ap.parse_args(argv)

    pool = json.load(open(args.pool))
    rids = sorted(str(r["id"]) for r in pool if str(r["id"]) != "full")

    meta = {}
    for path in (args.prep_fit, args.prep_test):
        for line in open(path):
            r = json.loads(line)
            meta[r["id"]] = (r["pid"], r["role"])

    # per-measurement score table: item -> route -> (p_gold, logprob_sum)
    items = defaultdict(dict)
    for r in load_rows(args.fit_dir):
        m = meta.get(str(r["id"]))
        if m and m[1].startswith("fit") and "p_gold" in r:
            items[str(r["id"])][str(r.get("route_id"))] = (
                float(r["p_gold"]), float(r["gold_logprob_sum"]))
    testv = defaultdict(list)
    for r in load_rows(args.test_dir):
        m = meta.get(str(r["id"]))
        if m and m[1] == "test" and r.get("correct") is not None:
            testv[(m[0], str(r.get("route_id")))].append(bool(r["correct"]))

    by_target = defaultdict(list)  # pid -> [item score-dict]
    for iid, sc in items.items():
        if all(r in sc for r in rids):
            by_target[meta[iid][0]].append(sc)
    tasks = sorted(t for t, its in by_target.items() if len(its) == 6
                   and all(len(testv.get((t, r), [])) == args.n_test for r in rids))
    N = len(tasks)
    Y = {(t, r): sum(testv[(t, r)]) for t in tasks for r in rids}
    print(f"complete targets: {N}")

    def aggregate(kind):
        F = {}
        for t in tasks:
            tot = defaultdict(float)
            for sc in by_target[t]:
                if kind == "raw":
                    for r in rids:
                        tot[r] += sc[r][0]
                elif kind == "sum":
                    for r in rids:
                        tot[r] += sc[r][1]
                elif kind == "soft":
                    z = sum(sc[r][0] for r in rids) or 1e-30
                    for r in rids:
                        tot[r] += sc[r][0] / z
                elif kind == "rank":
                    order = sorted(rids, key=lambda r: sc[r][0])
                    for k, r in enumerate(order):
                        tot[r] += k
            for r in rids:
                F[(t, r)] = tot[r]
        return F

    acc = lambda d: sum(d.values()) / (args.n_test * N)
    picks = {}
    for kind in ("raw", "soft", "rank", "sum"):
        F = aggregate(kind)
        pick = {t: max(rids, key=lambda r: F[(t, r)]) for t in tasks}
        picks[kind] = pick
        PP = {t: Y[(t, pick[t])] for t in tasks}
        DER = {t: Y[(t, pick[tasks[(i + 1) % N]])] for i, t in enumerate(tasks)}
        print(f"   PP_{kind:<5} acc {acc(PP):.3f}   derangement {acc(DER):.3f}   "
              f"distinct routes {len(set(pick.values()))}")
    agree = sum(1 for t in tasks if picks["raw"][t] == picks["soft"][t])
    print(f"   raw vs soft pick agreement: {agree}/{N}")

    print("\n   pool-size scaling (200 random subsets per K, PP_raw within subset):")
    Fraw = aggregate("raw")
    rng = random.Random(0)
    for K in (5, 10, 20, 40, len(rids)):
        pps, ors = [], []
        draws = 1 if K == len(rids) else 200
        for _ in range(draws):
            sub = rids if K == len(rids) else rng.sample(rids, K)
            pp = sum(Y[(t, max(sub, key=lambda r: Fraw[(t, r)]))] for t in tasks)
            orc = sum(max(Y[(t, r)] for r in sub) for t in tasks)
            pps.append(pp / (args.n_test * N))
            ors.append(orc / (args.n_test * N))
        print(f"     K={K:3d}  PP {sum(pps)/len(pps):.3f}   oracle {sum(ors)/len(ors):.3f}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
