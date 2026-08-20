"""Is there a consistent loop MOTIF across ARC problems, or is every repair bespoke?

657/657 discovered programs are near-unique, so exact-program reuse answers "no" by
construction. This asks the weaker and more interesting question: do repairs concentrate
on particular LAYERS / block positions / repeat counts more than the search's own
proposal distribution would produce by itself?

The control that matters: MCTS proposes loops with p_loop and block actions (max_k,
max_r), so raw layer frequencies are shaped by the proposal, not by what works. Every
comparison here is repairs vs the MCTS-evaluated-but-INVALID programs on the same
problems -- same proposal distribution, opposite outcome.

  python analyze_arc_loop_motifs.py --data_root ~/polar_out/mcts_arc_mc \
      --verify '~/polar_out/arc_verify.shard*.json'
"""
import argparse, glob, json, math, os, random, sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple


def loop_blocks(path: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Contiguous runs of repeated layers as (start_layer, block_len, n_passes).

    A looped block shows up in the executed path as the same ascending run appearing
    back to back, e.g. [.. 5 6 7 5 6 7 ..] -> (5, 3, 2).
    """
    p = list(path)
    out: List[Tuple[int, int, int]] = []
    i = 0
    while i < len(p):
        best = None
        for blen in range(1, 9):
            if i + 2 * blen > len(p):
                break
            blk = p[i:i + blen]
            if blk != sorted(set(blk)) or len(set(blk)) != blen:
                continue
            passes = 1
            j = i + blen
            while j + blen <= len(p) and p[j:j + blen] == blk:
                passes += 1
                j += blen
            if passes >= 2:
                best = (blk[0], blen, passes, j)
        if best:
            out.append((best[0], best[1], best[2]))
            i = best[3]
        else:
            i += 1
    return out


def looped_set(path: Sequence[int]) -> set:
    c = Counter(path)
    return {l for l, n in c.items() if n > 1}


def skipped_set(path: Sequence[int], D: int) -> set:
    return set(range(D)) - set(path)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a | b) else 0.0


def cross_problem_jaccard(groups: Dict[str, List[set]], rng: random.Random,
                          n_pairs: int = 20000) -> float:
    """Mean Jaccard over pairs drawn from DIFFERENT problems."""
    pids = [p for p, v in groups.items() if v]
    if len(pids) < 2:
        return float("nan")
    tot = cnt = 0.0
    for _ in range(n_pairs):
        a, b = rng.sample(pids, 2)
        tot += jaccard(rng.choice(groups[a]), rng.choice(groups[b]))
        cnt += 1
    return tot / cnt


def binom_p(k: int, n: int, p: float) -> float:
    """Two-sided-ish binomial tail: P(X >= k) if enriched else P(X <= k)."""
    if n == 0:
        return 1.0
    C = math.comb
    if k >= n * p:
        return sum(C(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))
    return sum(C(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="~/polar_out/mcts_arc_mc")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--diff", type=int, default=1)
    ap.add_argument("--depth", type=int, default=28)
    ap.add_argument("--verify", default="~/polar_out/arc_verify.shard*.json",
                    help="glob of verify_arc_programs.py outputs; restricts the repair "
                         "set to programs that survived the held-out orderings")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from analyze_arc_mcts import load_samples

    D = args.depth
    full = list(range(D))
    rng = random.Random(args.seed)

    surv: Dict[Tuple[str, tuple], bool] = {}
    for f in sorted(glob.glob(os.path.expanduser(args.verify))):
        for r in json.load(open(f))["rows"]:
            if r["group"] == "discovered":
                surv[(r["id"], tuple(r["path"]))] = bool(r["survived"])

    samples = load_samples(args.data_root, args.model, args.diff)

    # repair set = survived the held-out orderings, on a problem full depth got WRONG
    # null set   = evaluated by MCTS on those SAME problems and scored incorrect
    rep: Dict[str, List[List[int]]] = defaultdict(list)
    null: Dict[str, List[List[int]]] = defaultdict(list)
    for s in samples:
        if float(s.get("initial_score", 0)) >= 1.0:
            continue
        pid = str(s["id"])
        got = [list(p) for p in s.get("final_valid_transitions", []) if list(p) != full
               and surv.get((pid, tuple(p))) is True]
        if not got:
            continue
        rep[pid] = got
        null[pid] = [list(p) for p in s.get("final_invalid_transitions", [])
                     if list(p) != full and len(set(p)) < len(p)]  # loop-bearing nulls

    rep_progs = [p for v in rep.values() for p in v]
    null_progs = [p for v in null.values() for p in v]
    print(f"verified repair programs : {len(rep_progs)} over {len(rep)} problems")
    print(f"loop-bearing null programs: {len(null_progs)} over "
          f"{sum(1 for v in null.values() if v)} of the same problems\n")
    if not rep_progs or not null_progs:
        return 1

    # ---------------- per-layer loop enrichment vs the proposal ----------------
    rl = Counter(l for p in rep_progs for l in looped_set(p))
    nl = Counter(l for p in null_progs for l in looped_set(p))
    nr, nn = len(rep_progs), len(null_progs)
    print("layer | looped in repairs | looped in nulls | ratio |  p(binom vs null rate)")
    rows = []
    for l in range(D):
        pr, pn = rl[l] / nr, nl[l] / nn
        pv = binom_p(rl[l], nr, max(pn, 1e-9))
        rows.append((l, rl[l], pr, pn, pr / pn if pn else float("inf"), pv))
        flag = "  <<<" if pv < 0.05 and pr > pn else ("  (dep)" if pv < 0.05 else "")
        print(f"  L{l:<2}  {rl[l]:3d}/{nr}  {pr:5.3f}   "
              f"{nl[l]:4d}/{nn}  {pn:5.3f}   {pr/pn if pn else 9.99:4.2f}   {pv:.4f}{flag}")

    # ---------------- block geometry ----------------
    def blockstats(progs, name):
        bs = [b for p in progs for b in loop_blocks(p)]
        if not bs:
            print(f"\n{name}: no blocks parsed")
            return
        starts = Counter(b[0] for b in bs)
        print(f"\n{name}: {len(bs)} loop blocks over {len(progs)} programs")
        print(f"  block size  : {dict(sorted(Counter(b[1] for b in bs).items()))}")
        print(f"  passes      : {dict(sorted(Counter(b[2] for b in bs).items()))}")
        print(f"  start third : early L0-8 "
              f"{sum(v for k, v in starts.items() if k < 9) / len(bs):.2f} | "
              f"mid L9-18 {sum(v for k, v in starts.items() if 9 <= k < 19) / len(bs):.2f} | "
              f"late L19-27 {sum(v for k, v in starts.items() if k >= 19) / len(bs):.2f}")
        print(f"  top starts  : {starts.most_common(6)}")
    blockstats(rep_progs, "REPAIRS")
    blockstats(null_progs, "NULLS")

    # ---------------- cross-problem agreement ----------------
    rep_sets = {p: [looped_set(x) for x in v] for p, v in rep.items()}
    null_sets = {p: [looped_set(x) for x in v] for p, v in null.items()}
    j_rep = cross_problem_jaccard(rep_sets, rng)
    j_null = cross_problem_jaccard(null_sets, rng)
    print(f"\ncross-PROBLEM Jaccard of looped-layer sets:")
    print(f"  repairs vs repairs (different problems): {j_rep:.3f}")
    print(f"  nulls   vs nulls   (different problems): {j_null:.3f}")

    # within-problem agreement, for problems with >=2 verified repairs
    multi = [v for v in rep_sets.values() if len(v) >= 2]
    if multi:
        tot = cnt = 0.0
        for v in multi:
            for i in range(len(v)):
                for k in range(i + 1, len(v)):
                    tot += jaccard(v[i], v[k]); cnt += 1
        print(f"  repairs of the SAME problem ({len(multi)} problems): {tot / cnt:.3f}")

    # ---------------- is any single layer set broadly reusable? ----------------
    setc = Counter(frozenset(looped_set(p)) for p in rep_progs)
    prob_of_set = defaultdict(set)
    for pid, v in rep.items():
        for p in v:
            prob_of_set[frozenset(looped_set(p))].add(pid)
    best = sorted(prob_of_set.items(), key=lambda kv: -len(kv[1]))[:5]
    print(f"\nmost broadly-shared looped-layer sets (out of {len(setc)} distinct):")
    for s, pids in best:
        print(f"  {sorted(s)}  -> works on {len(pids)}/{len(rep)} problems")

    if args.out:
        json.dump({"n_repairs": nr, "n_nulls": nn, "layer_rows": rows,
                   "jaccard": {"repair_cross": j_rep, "null_cross": j_null}},
                  open(os.path.expanduser(args.out), "w"), indent=1)
        print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
