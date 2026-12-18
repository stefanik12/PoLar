"""Check: arc.vote15 / arc.select == the code that produced the paper's ARC numbers, on the only ARC evidence
with every program's test record that survives (DeepSeek, 60 training tasks, tf5 rerun on held-out orderings:
banked arms arc_fit60 / arc_test60). CPU only.

    python -m dynroute.checks.check_arc_vote      (from the repository root)
`original` below is the Aug-20 /tmp/arcrepro/arc_ensemble.py (the .540 run) copied verbatim from the session
transcript, with only its file loading replaced by the banked rows. The 177-task logs it ran on are lost, so
the .540 itself cannot be re-run; the test records of those logs were short-circuited, so each recipe is run
both on the complete records and on records truncated the way the plain pass stored them.
"""
import random
from collections import defaultdict

from dynroute import arc, bank


def original(fit, test):
    """Verbatim from the transcript (loading replaced). fit: {(task, route): {(item, ord): p}};
    test: {(task, route): (picks, golds, correct)}."""
    rids = sorted({rid for _, rid in test} - {"full"})
    tasks = sorted({t for t, _ in test if (t, "full") in test})
    tasks = [t for t in tasks if all((t, r) in test for r in rids)
             and all(len(fit.get((t, r), {})) >= 16 for r in rids + ["full"])]
    FULL, PP, VOTE = {}, {}, {}
    for t in tasks:
        FULL[t] = int(test[(t, "full")][2])
        items = sorted(fit[(t, rids[0])].keys())
        F = {r: sum(fit[(t, r)][i] for i in items) / len(items) for r in rids}
        PP[t] = int(test[(t, max(rids, key=F.get))][2])
        rng = random.Random(f"arcbag:{t}")
        n = len(items); s = n // 2
        subs, seen = [], set()
        while len(subs) < 15:
            half = tuple(sorted(rng.sample(items, s)))
            comp = tuple(sorted(set(items) - set(half)))
            for cand in ((half, comp) if len(subs) <= 13 else (half,)):
                if cand not in seen and len(subs) < 15:
                    seen.add(cand); subs.append(list(cand))
        members = []
        for sub in subs:
            m = max(rids, key=lambda r: sum(fit[(t, r)][i] for i in sub) / len(sub))
            oob = [i for i in items if i not in set(sub)]
            w = sum(fit[(t, m)][i] for i in oob) / len(oob)
            members.append((m, w))
        best = {}
        for m, w in members:
            best[m] = max(best.get(m, 0), w)
        golds = test[(t, rids[0])][1]
        k = len(golds)
        ok = True
        for o in range(k):
            tally = defaultdict(float)
            for m, w in best.items():
                picks = test[(t, m)][0]
                if o < len(picks):
                    tally[picks[o]] += max(w, 0.01)
            if not tally or max(tally, key=tally.get) != golds[o]:
                ok = False; break
        VOTE[t] = int(ok)
    return tasks, FULL, PP, VOTE


def truncate(answer):
    """The record the short-circuiting plain pass would have stored: picks and golds up to the first miss."""
    p, g = answer.split("|")
    k = next((i + 1 for i, (a, b) in enumerate(zip(p, g)) if a != b), len(p))
    return f"{p[:k]}|{g[:k]}"


if __name__ == "__main__":
    ev = arc.evidence(bank.rows("arc_fit60"))
    rows = bank.rows("arc_test60")
    for label, ans in (("complete records", lambda a: a), ("records truncated as stored by the plain pass", truncate)):
        test = {(r["id"].split("-")[1], r["route_id"]): (*ans(r["answer"]).split("|"), r["correct"]) for r in rows}
        tasks, FULL, PP, VOTE = original(ev, test)
        ours_vote = {t: arc.vote15(t, {r: c for (tt, r), c in ev.items() if tt == t},
                                   {r: f"{test[(t, r)][0]}|{test[(t, r)][1]}" for (tt, r) in test if tt == t}) for t in tasks}
        progs = sorted({r for _, r in test} - {"full"})
        ours_pp = {t: test[(t, arc.select({r: c for (tt, r), c in ev.items() if tt == t}, progs))][2] for t in tasks}
        n = len(tasks)
        print(f"{label}: N={n} | original: full {sum(FULL.values())/n:.3f} Program {sum(PP.values())/n:.3f} "
              f"Vote15 {sum(VOTE.values())/n:.3f} | dynroute: Program {sum(ours_pp.values())/n:.3f} "
              f"Vote15 {sum(ours_vote.values())/n:.3f} | per-task identical: Program {all(int(ours_pp[t]) == PP[t] for t in tasks)}, "
              f"Vote15 {all(int(ours_vote[t]) == VOTE[t] for t in tasks)}")
