"""Reconstructed ARC 15-member OOB vote (the lost /tmp/arcrepro/arc_ensemble.py),
ported from recovered_arc_vote/arc2_verdict_v2.py's fold-based recipe. GPU-free.

Members = evidence-cell folds (ci % M): each member fits the candidate pool on its
TRAINING folds (ci%M != m), takes the argmax-mean-P(gold) route, and is weighted by
that route's HELD-OUT fold (ci%M == m). Members then soft-vote their selected route's
per-ordering answer; a task is correct only if the voted letter matches gold under all
held-out orderings (k=consistency). Selection is from demonstration evidence only; the
test query/orderings are never scored before selection.

Prints baseline(full) / fitted-argmax(Program) / vote / oracle. Validate against the
documented eval-split anchors .273 / .432 / .540 / .869.

  python arc_ensemble.py --fit '<glob of fit dirs>' --test '<glob of test dirs>' \
      --pool pool_arc_oneshot.json [--include_full]
"""
import argparse, glob, json, collections


def load(pattern):
    rows = []
    for d in glob.glob(pattern):
        for f in glob.glob(f"{d}/results.shard*.jsonl"):
            for l in open(f):
                if l.strip():
                    try:
                        rows.append(json.loads(l))
                    except json.JSONDecodeError:
                        pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pool", default="pool_arc_oneshot.json")
    ap.add_argument("--members", type=int, default=15)
    ap.add_argument("--include_full", action="store_true",
                    help="include identity (full) as a vote candidate, as arc2_verdict did")
    args = ap.parse_args()

    cands = [str(r["id"]) for r in json.load(open(args.pool))]
    progs = [c for c in cands if c != "full"]
    vote_cands = cands if args.include_full else progs

    # fit evidence: (task, route) -> list of per-(demo x ordering) P(gold) cells
    ev = collections.defaultdict(list)
    for r in load(args.fit):
        pga = r.get("p_gold_all")
        if not pga:
            continue
        task = str(r["id"]).rsplit("-fit", 1)[0]
        ev[(task, str(r["route_id"]))].extend(pga)

    # test outcomes: picks per held-out ordering + gold letters (parsed from "answer")
    test = {}
    for r in load(args.test):
        ans = str(r.get("answer") or "")
        golds = ans.split("|")[1] if "|" in ans else ""
        picks = r.get("picks") or list(ans.split("|")[0])
        test[(str(r["id"]), str(r["route_id"]))] = {
            "picks": picks, "golds": golds, "correct": bool(r.get("correct"))}

    tasks = sorted({t for (t, rr) in test if rr == "full"})
    tasks = [t for t in tasks
             if (t, "full") in test
             and all(ev.get((t, c)) for c in cands)
             and all((t, c) in test for c in cands)]
    N = len(tasks)
    M = args.members
    if N == 0:
        print("no complete tasks")
        return

    def selected_route(t, m):
        best, bs = None, -1.0
        for c in vote_cands:
            cells = ev[(t, c)]
            tr = [p for ci, p in enumerate(cells) if ci % M != m]
            s = sum(tr) / len(tr) if tr else 0.0
            if s > bs:
                bs, best = s, c
        return best

    def voteK(t):
        golds = test[(t, "full")]["golds"]
        no = len(golds)
        ovotes = [collections.defaultdict(float) for _ in range(no)]
        for m in range(M):
            best = selected_route(t, m)
            held = [p for ci, p in enumerate(ev[(t, best)]) if ci % M == m]
            w = sum(held) / len(held) if held else 0.0
            pk = test[(t, best)]["picks"]
            for o in range(min(no, len(pk))):
                ovotes[o][pk[o]] += w
        for o in range(no):
            if not ovotes[o] or max(ovotes[o], key=ovotes[o].get) != golds[o]:
                return False
        return True

    def argmax_prog(t):
        return max(progs, key=lambda c: sum(ev[(t, c)]) / len(ev[(t, c)]))

    base = sum(test[(t, "full")]["correct"] for t in tasks) / N
    prog = sum(test[(t, argmax_prog(t))]["correct"] for t in tasks) / N
    vote = sum(voteK(t) for t in tasks) / N
    orc = sum(1 for t in tasks if any(test[(t, c)]["correct"] for c in progs)) / N
    tag = "vote%d%s" % (M, "+full" if args.include_full else "")
    print(f"N={N} | baseline(full) {base:.3f} | fitted-argmax(Program) {prog:.3f} | "
          f"{tag} {vote:.3f} | oracle {orc:.3f}")


if __name__ == "__main__":
    main()
