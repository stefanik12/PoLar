"""Demo-only program selection on one-shot ARC: how much of the existence headroom can
be reached using ONLY the two demonstrations of each problem?

Diagnosis this addresses: reducing a program's demo behaviour to pass/fail leaves 2 bits
to choose among ~100 candidates, so candidates tie in blocks and the tie-break (a global
route-quality prior) becomes the whole policy. --full_evidence now records the
forced-choice probability and margin per ordering, so programs can be ranked
continuously. Every selector here uses demo labels only; nothing reads a test label.

Scoring is always on the HELD-OUT option orderings of the test items, and any
hyper-parameter is chosen by nested CV over tasks (never on the scored fold).
"""
import argparse, json, os, random, sys
from collections import Counter, defaultdict
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_rows(d: str) -> List[dict]:
    import glob
    out = []
    for f in glob.glob(os.path.join(os.path.expanduser(d), "results.shard*.jsonl")):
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", default="/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_demo_evidence")
    ap.add_argument("--test", default="/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_oneshot_verfull")
    ap.add_argument("--problems", default="data/arc1-oneshot-train.jsonl")
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    pool = json.load(open(args.pool))
    rids = [str(r["id"]) for r in pool if str(r["id"]) != "full"]
    rset = set(rids)

    # item id -> (task, role)
    meta = {}
    for line in open(args.problems):
        r = json.loads(line)
        meta[r["id"]] = (r["task_id"], r["role"])

    # ---- demo evidence: (task, route) -> continuous features -------------------
    ev: Dict[tuple, Dict[str, float]] = defaultdict(dict)
    for r in load_rows(args.demo):
        m = meta.get(str(r["id"]))
        rid = str(r.get("route_id"))
        if not m or rid not in rset or "margin" not in r:
            continue
        t, role = m
        if role not in ("fitA", "fitB"):
            continue
        ev[(t, rid)][role] = r

    # ---- test outcome on the held-out orderings --------------------------------
    out: Dict[tuple, Dict[str, bool]] = defaultdict(dict)
    for r in load_rows(args.test):
        m = meta.get(str(r["id"]))
        rid = str(r.get("route_id"))
        if not m or rid not in rset:
            continue
        t, role = m
        # The results dir also holds fit-item records from an earlier interrupted run;
        # keeping them would inflate the per-(task,route) entry count and silently drop
        # otherwise-complete tasks from the completeness filter below.
        if role not in ("testA", "testB"):
            continue
        out[(t, rid)][role] = bool(r["correct"])

    tasks = sorted({t for (t, _) in ev}
                   & {t for (t, _) in out})
    tasks = [t for t in tasks
             if all(len(ev.get((t, r), {})) == 2 for r in rids)
             and all(len(out.get((t, r), {})) == 2 for r in rids)]
    N = len(tasks)
    print(f"tasks with complete demo evidence AND held-out test block: {N}")
    print(f"routes: {len(rids)}\n")

    # ---- features -------------------------------------------------------------
    F: Dict[tuple, Dict[str, float]] = {}
    for t in tasks:
        for r in rids:
            a, b = ev[(t, r)]["fitA"], ev[(t, r)]["fitB"]
            F[(t, r)] = {
                "pass2": int(a["correct"]) + int(b["correct"]),          # 0..2 (old signal)
                "npass": a["n_pass"] + b["n_pass"],                       # 0..6 (finer)
                "marg": (a["margin"] + b["margin"]) / 2,                  # continuous
                "marg_min": min(a["margin_min"], b["margin_min"]),
                "pgold": (a["p_gold"] + b["p_gold"]) / 2,
            }
    Y = {(t, r): int(out[(t, r)]["testA"]) + int(out[(t, r)]["testB"]) for t in tasks for r in rids}

    def prior(t, r, key):
        """Route quality from demo evidence on all OTHER tasks (leave-one-task-out)."""
        s = PRIOR_SUM[key][r] - F[(t, r)][key]
        return s / (N - 1)

    PRIOR_SUM = {k: {r: sum(F[(t, r)][k] for t in tasks) for r in rids}
                 for k in ("pass2", "npass", "marg", "marg_min", "pgold")}

    # within-task z-score of a feature: removes problem difficulty, keeps the ranking
    def zfeat(t, key):
        vals = [F[(t, r)][key] for r in rids]
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        return {r: (F[(t, r)][key] - mu) / sd for r in rids}

    Z = {k: {t: zfeat(t, k) for t in tasks} for k in ("marg", "npass", "pgold")}

    acc = lambda ts, pick: sum(Y[(t, pick(t))] for t in ts) / (2 * len(ts))

    def mk(pkey, fkey, lam, z=False):
        def pick(t):
            ev_ = Z[fkey][t] if z else {r: F[(t, r)][fkey] for r in rids}
            return max(sorted(rids), key=lambda r: prior(t, r, pkey) + lam * ev_[r])
        return pick

    LAMS = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    rng = random.Random(args.seed)

    def nested(pkey, fkey, z=False):
        outer, chosen = [], []
        for _ in range(args.reps):
            ts = tasks[:]
            rng.shuffle(ts)
            folds = [ts[i::args.folds] for i in range(args.folds)]
            for f in range(args.folds):
                te = folds[f]
                tr = [t for j, fo in enumerate(folds) if j != f for t in fo]
                lam = max(LAMS, key=lambda l: acc(tr, mk(pkey, fkey, l, z)))
                chosen.append(lam)
                outer.append(acc(te, mk(pkey, fkey, lam, z)))
        return sum(outer) / len(outer), Counter(chosen).most_common(1)[0][0]

    full_acc = None
    fr = [r for r in load_rows(args.test) if str(r.get("route_id")) == "full"]
    seen = {}
    for r in fr:
        m = meta.get(str(r["id"]))
        if m and m[0] in set(tasks):
            seen[(m[0], m[1])] = bool(r["correct"])
    if seen:
        full_acc = sum(seen.values()) / len(seen)

    print("=== selectors (demo labels only; scored on held-out orderings) ===")
    if full_acc is not None:
        print(f"  {'full depth (no program)':44s} {full_acc:.3f}")
    const = acc(tasks, lambda t: max(sorted(rids), key=lambda r: prior(t, r, "marg")))
    const_p = acc(tasks, lambda t: max(sorted(rids), key=lambda r: prior(t, r, "pass2")))
    print(f"  {'constant: best route by pass-rate prior':44s} {const_p:.3f}")
    print(f"  {'constant: best route by margin prior':44s} {const:.3f}")
    print(f"  {'pure per-task: argmax mean demo margin':44s} "
          f"{acc(tasks, mk('marg','marg',1e9)):.3f}")
    print(f"  {'pure per-task: argmax demo pass count':44s} "
          f"{acc(tasks, mk('marg','npass',1e9)):.3f}")
    print()
    print("  combined, lambda by nested CV over tasks:")
    rows = []
    # Prior held FIXED at the strongest one (pass-rate) for every row, so the comparison
    # isolates the per-task evidence term. Pairing each feature with a prior of its own
    # kind confounds the two: the margin prior alone is ~4.5 points weaker than the
    # pass-rate prior, which penalises the margin rows for the wrong reason.
    for pkey, fkey, z, label in (
            ("pass2", "pass2", False, "pass/fail evidence (2 bits)  [old]"),
            ("pass2", "npass", False, "per-ordering pass count 0..6"),
            ("pass2", "marg", False, "mean margin (continuous)"),
            ("pass2", "marg_min", False, "worst-ordering margin"),
            ("pass2", "pgold", False, "mean P(gold option)"),
            ("pass2", "marg", True, "mean margin, z-scored within task"),
            ("pass2", "npass", True, "pass count, z-scored within task"),
            ("pass2", "pgold", True, "P(gold), z-scored within task")):
        a, lam = nested(pkey, fkey, z)
        rows.append((label, a, lam))
        print(f"    {label:42s} {a:.3f}   (modal lam={lam})")

    best = max(rows, key=lambda x: x[1])
    print(f"\n  best: {best[0]} at {best[1]:.3f}")
    # paired sign test of the best selector against the constant
    pk = mk("pass2", {"pass/fail evidence (2 bits)  [old]": "pass2",
                     "per-ordering pass count 0..6": "npass",
                     "mean margin (continuous)": "marg",
                     "worst-ordering margin": "marg_min",
                     "mean P(gold option)": "pgold",
                     "mean margin, z-scored within task": "marg",
                     "pass count, z-scored within task": "npass",
                     "P(gold), z-scored within task": "pgold"}[best[0]],
             best[2], z="z-scored" in best[0])
    base = lambda t: max(sorted(rids), key=lambda r: prior(t, r, "pass2"))
    w = sum(1 for t in tasks if Y[(t, pk(t))] > Y[(t, base(t))])
    l = sum(1 for t in tasks if Y[(t, pk(t))] < Y[(t, base(t))])
    print(f"  paired vs constant: better on {w} tasks, worse on {l}, net {w - l:+d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
