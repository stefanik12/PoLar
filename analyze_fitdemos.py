"""Per-problem path selection in the 3-DEMO format, on the unseen eval split.

Completes the missing cell: fixed routes were measured in the 3-demo format (A020 .475
on the eval split) but per-problem selection had only ever been run in the weaker
one-shot format. Here paths are fitted on leave-one-demo-out items (prep_arc_fitdemos:
~3 demos x 8 option orderings per task) and the argmax-P(gold) path is applied to the
task's 3-demo test item.

Also answers "did more trials help": selection quality as a function of how many
orderings per demo (1..8) and how many demos are used, subsampled from the recorded
per-ordering values.

  python analyze_fitdemos.py \
      --fit '/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_fitdemos_eval_q*' \
      --test '/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_evalfull_*'
"""
import argparse, glob, json, math, os, random, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_rows(pattern):
    out = []
    for d in glob.glob(os.path.expanduser(pattern)):
        for f in glob.glob(os.path.join(d, "results.shard*.jsonl")):
            with open(f) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return out


def sign_test(a, b, tasks):
    w = sum(1 for t in tasks if a[t] > b[t])
    l = sum(1 for t in tasks if a[t] < b[t])
    n = w + l
    if n == 0:
        return w, l, 1.0
    p = 2 * min(sum(math.comb(n, i) for i in range(w, n + 1)),
                sum(math.comb(n, i) for i in range(0, w + 1))) / 2 ** n
    return w, l, min(p, 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", default="/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_fitdemos_eval_q*")
    ap.add_argument("--test", default="/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_evalfull_*")
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--fit_items", default="data/arc1-fitdemos-eval.jsonl")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    pool = json.load(open(args.pool))
    rids = [str(r["id"]) for r in pool if str(r["id"]) != "full"]
    rset = set(rids) | {"full"}

    item_task = {}
    for line in open(args.fit_items):
        r = json.loads(line)
        item_task[r["id"]] = r["task_id"]

    # fit evidence: (task, route) -> list over fit items of p_gold_all (8 floats each)
    ev = defaultdict(dict)
    for r in load_rows(args.fit):
        rid = str(r.get("route_id"))
        t = item_task.get(str(r["id"]))
        if t is None or rid not in rset or "p_gold_all" not in r:
            continue
        ev[(t, rid)][str(r["id"])] = r["p_gold_all"]

    # test outcomes (k3, standard orderings -- the same basis as A020's .475)
    test = {}
    for r in load_rows(args.test):
        rid = str(r.get("route_id"))
        if rid in rset:
            test[(str(r["id"]).replace("arc1e-", ""), rid)] = bool(r["correct"])

    n_fit_per_task = Counter(t for (t, _) in ev if _ == "full" for t in [t])
    tasks = sorted({t for (t, r) in ev if r == "full"})
    tasks = [t for t in tasks
             if all(len(ev.get((t, r), {})) == len(ev[(t, "full")]) for r in rids)
             and all((t, r) in test for r in list(rids) + ["full"])]
    N = len(tasks)
    print(f"tasks with complete fit evidence AND test outcomes: {N}/177")
    if N == 0:
        return 1
    n_items = sum(len(ev[(t, "full")]) for t in tasks)
    print(f"fit items used: {n_items} (mean {n_items / N:.1f} demos/task, 8 orderings each)\n")

    def select(t, n_demos=None, n_ord=8):
        """argmax over routes of mean P(gold), restricted to the first n_demos fit
        items and the first n_ord orderings of each."""
        best_r, best_s = None, -1.0
        items = sorted(ev[(t, "full")])[: n_demos]
        for r in sorted(rids):
            vals = []
            for it in items:
                vals.extend(ev[(t, r)][it][: n_ord])
            s = sum(vals) / len(vals)
            if s > best_s:
                best_r, best_s = r, s
        return best_r

    Y = {(t, r): int(test[(t, r)]) for t in tasks for r in list(rids) + ["full"]}
    acc = lambda d: sum(d.values()) / N

    FULL = {t: Y[(t, "full")] for t in tasks}
    SEL = {t: Y[(t, select(t))] for t in tasks}
    fixed = {r: sum(Y[(t, r)] for t in tasks) / N for r in rids}

    # cross-fitted best fixed route (choose on half the tasks, score on the other)
    cf = []
    for _ in range(200):
        ts = tasks[:]
        rng.shuffle(ts)
        h = len(ts) // 2
        for tr, te in ((ts[:h], ts[h:]), (ts[h:], ts[:h])):
            b = max(rids, key=lambda r: sum(Y[(t, r)] for t in tr))
            cf.append(sum(Y[(t, b)] for t in te) / len(te))

    print("=== 3-demo format, unseen eval split, k=3 consistency ===")
    print(f"  full depth                                {acc(FULL):.3f}")
    for r in ("A020", "M027", "M047"):
        if r in fixed:
            print(f"  fixed {r:26s}          {fixed[r]:.3f}")
    print(f"  best fixed, cross-fitted                  {sum(cf) / len(cf):.3f}")
    print(f"  best fixed, in-sample max ({max(fixed, key=fixed.get)})          "
          f"{max(fixed.values()):.3f}   (hindsight)")
    print(f"  PER-PROBLEM, own demos, argmax P(gold)    {acc(SEL):.3f}")
    orc = sum(1 for t in tasks if any(Y[(t, r)] for r in rids)) / N
    print(f"  pool oracle (hindsight, same orderings)   {orc:.3f}")

    print("\n=== paired sign tests ===")
    for name, other in (("full depth", FULL),
                        ("A020", {t: Y[(t, "A020")] for t in tasks}),
                        ("M027", {t: Y[(t, "M027")] for t in tasks})):
        w, l, p = sign_test(SEL, other, tasks)
        print(f"  per-problem vs {name:12s} better {w:3d} / worse {l:3d} / "
              f"net {w - l:+4d}   p={p:.3g}")

    print("\n=== what did more trials buy? (selection accuracy vs evidence size) ===")
    print("  orderings/demo:  " + "  ".join(f"{k}" for k in (1, 2, 3, 4, 6, 8)))
    for nd, lab in ((1, "1 demo "), (2, "2 demos"), (None, "all    ")):
        row = []
        for k in (1, 2, 3, 4, 6, 8):
            row.append(sum(Y[(t, select(t, nd, k))] for t in tasks) / N)
        print(f"  {lab}:        " + "  ".join(f"{a:.3f}"[1:] for a in row))
    sel3 = {t: Y[(t, select(t, 2, 3))] for t in tasks}   # the old one-shot budget
    w, l, p = sign_test(SEL, sel3, tasks)
    print(f"\n  full evidence (all demos x 8) vs old budget (2 demos x 3): "
          f"better {w} / worse {l} / net {w - l:+d}  p={p:.3g}")

    picks = Counter(select(t) for t in tasks)
    print(f"\n  distinct routes chosen: {len(picks)}; top {picks.most_common(5)}")
    if args.out:
        json.dump({"n": N, "full": acc(FULL), "sel": acc(SEL), "fixed": fixed,
                   "crossfit": sum(cf) / len(cf), "oracle": orc},
                  open(os.path.expanduser(args.out), "w"), indent=1)
        print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
