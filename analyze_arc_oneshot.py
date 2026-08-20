"""Within-task program transfer on one-shot ARC: fit programs on a task's own
demonstrations, then apply them to its test example.

Reads the results of evaluating a FIXED route pool on the four one-shot roles per task
(prep_arc_oneshot.py): fitA, fitB (demonstrations held out one at a time -- labels
known at inference time) and testA, testB (the real query under each demo as context).

Three questions, in order:

1. DEMO-TO-DEMO agreement. Does a route that fits demo A also fit demo B, more than
   the route's own base rate would predict? Reported as lift = P(fits B | fits A) /
   P(fits B), which divides out both route quality and task difficulty, plus Jaccard
   and a per-task permutation null.

2. DEMO-TO-TEST transfer. Among routes selected only from demo evidence, how often does
   the selection correct a test item full depth got wrong -- and how often does it break
   one full depth got right? Net is what matters; the intervention is only worth making
   if corrections exceed regressions.

3. Ceilings. The pool oracle (any route corrects the test item) bounds what better
   selection could buy, and the best single fixed route bounds what per-task selection
   adds over just picking one good program globally.

  python analyze_arc_oneshot.py --results ~/polar_out/arc_oneshot_train
"""
import argparse, glob, json, os, random, sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def load(results_dir: str) -> Dict[Tuple[str, str], bool]:
    """(item_id, route_id) -> correct"""
    out: Dict[Tuple[str, str], bool] = {}
    for f in glob.glob(os.path.join(os.path.expanduser(results_dir),
                                    "results.shard*.jsonl")):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rid = r.get("route_id")
                if rid is not None:
                    out[(str(r["id"]), str(rid))] = bool(r["correct"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="~/polar_out/arc_oneshot_train")
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--problems", default="data/arc1-oneshot-train.jsonl")
    ap.add_argument("--full_id", default="full")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    res = load(args.results)
    pool = json.load(open(args.pool))
    rids = [str(r["id"]) for r in pool if str(r["id"]) != args.full_id]
    tasks = sorted({json.loads(l)["task_id"] for l in open(args.problems) if l.strip()})
    prefix = json.loads(open(args.problems).readline())["id"].split("-")[0]

    def item(tid, role):
        return f"{prefix}-{tid}-{role}"

    def ok(tid, role, rid):
        return res.get((item(tid, role), rid))

    # keep only tasks whose full 4 x |pool| block finished (the run is resumable, so a
    # partial shard would otherwise silently bias the agreement rates)
    done = [t for t in tasks
            if all(ok(t, ro, r) is not None
                   for ro in ("fitA", "fitB", "testA", "testB")
                   for r in rids + [args.full_id])]
    print(f"tasks with a complete pool x role block: {len(done)}/{len(tasks)}")
    if not done:
        return 1
    print(f"pool: {len(rids)} routes + full\n")

    # ---------------- full-depth reference per role ----------------
    print("full-depth accuracy by role (one-shot, k=3 consistency):")
    for ro in ("fitA", "fitB", "testA", "testB"):
        a = sum(bool(ok(t, ro, args.full_id)) for t in done)
        print(f"  {ro:6s} {a}/{len(done)} = {a / len(done):.3f}")

    # ---------------- 1. demo-to-demo agreement ----------------
    # "fits" = route answers that demo correctly. "corrects" = fits AND full depth failed.
    def sets(tid, mode):
        fa, fb = set(), set()
        for r in rids:
            if mode == "fits":
                if ok(tid, "fitA", r):
                    fa.add(r)
                if ok(tid, "fitB", r):
                    fb.add(r)
            else:
                if ok(tid, "fitA", r) and not ok(tid, "fitA", args.full_id):
                    fa.add(r)
                if ok(tid, "fitB", r) and not ok(tid, "fitB", args.full_id):
                    fb.add(r)
        return fa, fb

    out: Dict[str, object] = {}
    for mode in ("fits", "corrects"):
        num = den = 0          # P(fits B | fits A) numerator/denominator
        base_n = base_d = 0    # P(fits B) over the same tasks
        jac = []
        perm = []
        n_task = 0
        for t in done:
            fa, fb = sets(t, mode)
            if not fa:
                continue
            n_task += 1
            num += len(fa & fb)
            den += len(fa)
            base_n += len(fb) * len(fa)      # expectation if independent
            base_d += len(rids) * len(fa)
            jac.append(len(fa & fb) / len(fa | fb) if (fa | fb) else 0.0)
            # per-task permutation: keep |fa|, redraw which routes it contains
            fake = set(rng.sample(rids, len(fa)))
            perm.append(len(fake & fb) / len(fake) if fake else 0.0)
        if not den:
            print(f"\n[{mode}] no tasks with a non-empty fitA set")
            continue
        cond = num / den
        base = base_n / base_d
        print(f"\n[{mode}] tasks with >=1 route fitting demo A: {n_task}/{len(done)}")
        print(f"  P(route also {mode} demo B | {mode} demo A) : {cond:.3f}")
        print(f"  base rate P({mode} demo B) over same tasks   : {base:.3f}")
        print(f"  LIFT                                        : {cond / base:.2f}x")
        print(f"  permutation control (random same-size set)   : "
              f"{sum(perm) / len(perm):.3f}")
        print(f"  mean Jaccard(fitA-set, fitB-set)             : "
              f"{sum(jac) / len(jac):.3f}")
        out[f"agree_{mode}"] = {"cond": cond, "base": base, "lift": cond / base,
                                "perm": sum(perm) / len(perm),
                                "jaccard": sum(jac) / len(jac), "n_task": n_task}

    # ---------------- 2. demo-to-test transfer ----------------
    # Selection uses demo evidence ONLY. Applied to both test roles; a policy is scored
    # against full depth on the same items (corrections minus regressions).
    def evaluate_policy(name, pick):
        corr = regr = same = abst = 0
        n_full_ok = n_pol_ok = 0
        for t in done:
            fa, fb = sets(t, "fits")
            r = pick(t, fa, fb)
            for ro in ("testA", "testB"):
                f_ok = bool(ok(t, ro, args.full_id))
                n_full_ok += f_ok
                if r is None:
                    abst += 1
                    n_pol_ok += f_ok
                    continue
                p_ok = bool(ok(t, ro, r))
                n_pol_ok += p_ok
                if p_ok and not f_ok:
                    corr += 1
                elif f_ok and not p_ok:
                    regr += 1
                else:
                    same += 1
        n = 2 * len(done)
        print(f"  {name:34s} acc {n_pol_ok}/{n} = {n_pol_ok / n:.3f}  "
              f"(full {n_full_ok / n:.3f})  corrected {corr}  regressed {regr}  "
              f"net {corr - regr:+d}  abstained {abst}")
        return {"name": name, "acc": n_pol_ok / n, "full": n_full_ok / n,
                "corrected": corr, "regressed": regr, "net": corr - regr,
                "abstained": abst}

    # Route prior: how often each route fits a demo across ALL tasks. Uses demo labels
    # only (never test labels), so it is legal at inference time; computed
    # leave-one-task-out so a task cannot vote for its own selection.
    fit_count = {r: 0 for r in rids}
    for t in done:
        for ro in ("fitA", "fitB"):
            for r in rids:
                if ok(t, ro, r):
                    fit_count[r] += 1
    per_task = {t: {r: int(bool(ok(t, "fitA", r))) + int(bool(ok(t, "fitB", r)))
                    for r in rids} for t in done}

    def best_by_prior(t, cand):
        """Highest leave-one-task-out demo-fit rate among `cand`; id as tie-break."""
        if not cand:
            return None
        return max(sorted(cand), key=lambda r: fit_count[r] - per_task[t][r])

    print("\ndemo-to-test transfer (selection from demo evidence only):")
    pols = []
    # the strict rule the question asks about, with an arbitrary vs a principled tie-break
    pols.append(evaluate_policy("fits BOTH demos, first-id tie-break",
                                lambda t, a, b: (sorted(a & b)[0] if (a & b) else None)))
    pols.append(evaluate_policy("fits BOTH demos, best-prior tie-break",
                                lambda t, a, b: best_by_prior(t, a & b)))
    pols.append(evaluate_policy("fits EITHER demo, best-prior",
                                lambda t, a, b: best_by_prior(t, a | b)))
    pols.append(evaluate_policy(
        "CORRECTS both demos, best-prior",
        lambda t, a, b: (lambda c: best_by_prior(t, c[0] & c[1]))(sets(t, "corrects"))))
    # two-level: only intervene when the task looks hard, i.e. full depth misses a demo
    def twolevel(t, a, b):
        hard = (not ok(t, "fitA", args.full_id)) or (not ok(t, "fitB", args.full_id))
        return best_by_prior(t, a & b) if hard else None
    pols.append(evaluate_policy("fits BOTH + hard-task gate", twolevel))
    pols.append(evaluate_policy("best-prior route, ignore this task",
                                lambda t, a, b: best_by_prior(t, set(rids))))
    pols.append(evaluate_policy("random pool route (control)",
                                lambda t, a, b: rng.choice(rids)))
    pols.append(evaluate_policy("always full depth (baseline)",
                                lambda t, a, b: None))

    szb = [len(sets(t, "fits")[0] & sets(t, "fits")[1]) for t in done]
    szc = [len((lambda c: c[0] & c[1])(sets(t, "corrects"))) for t in done]
    print(f"\nroutes fitting BOTH demos per task: mean {sum(szb) / len(szb):.1f} of "
          f"{len(rids)}, zero on {szb.count(0)}/{len(done)} tasks")
    print(f"routes CORRECTING both demos per task: mean {sum(szc) / len(szc):.1f}, "
          f"zero on {szc.count(0)}/{len(done)} tasks")

    # ---------------- 3. ceilings ----------------
    orc = 0
    for t in done:
        for ro in ("testA", "testB"):
            if ok(t, ro, args.full_id) or any(ok(t, ro, r) for r in rids):
                orc += 1
    n = 2 * len(done)
    best_r, best_a = None, -1
    for r in rids:
        a = sum(bool(ok(t, ro, r)) for t in done for ro in ("testA", "testB"))
        if a > best_a:
            best_r, best_a = r, a
    full_a = sum(bool(ok(t, ro, args.full_id)) for t in done for ro in ("testA", "testB"))
    print(f"\nceilings on the same test items (n={n}):")
    print(f"  always full depth            : {full_a / n:.3f}")
    print(f"  best SINGLE fixed route ({best_r}) : {best_a / n:.3f}")
    print(f"  pool oracle (any route works): {orc / n:.3f}")

    out["policies"] = pols
    out["ceilings"] = {"full": full_a / n, "best_single": best_a / n,
                       "best_single_id": best_r, "oracle": orc / n, "n": n}
    if args.out:
        json.dump(out, open(os.path.expanduser(args.out), "w"), indent=1)
        print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
