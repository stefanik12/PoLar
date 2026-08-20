"""Summarise MCTS program discovery on the multiple-choice textual ARC set, and emit
a route pool of the discovered winners.

Mirrors analyze_mcts_direct.py, plus the MC-specific accounting that matters here: a
forced-choice program always emits a legal letter, so its floor is chance rather than
zero, and "valid" has to be read against the (1/n_options)**k guessing rate. Use
verify_arc_programs.py to convert that caveat into a measured false-positive rate.

  python analyze_arc_mcts.py --data_root ~/polar_out/mcts_arc_mc \
      [--routes_out routes_arc.json] [--out ~/polar_out/arc_mcts_analysis.json]
"""
import argparse, glob, json, os, sys
from collections import Counter
from typing import Any, Dict, List

D_DEFAULT = 28


def load_samples(data_root: str, model: str, diff: int) -> List[Dict[str, Any]]:
    base = os.path.join(os.path.expanduser(data_root), model, f"dart-math-diff-{diff}")
    merged = os.path.join(base, "merged_mcts_samples.json")
    if os.path.exists(merged):
        return json.load(open(merged)).get("samples", [])
    out, seen = [], set()
    for f in sorted(glob.glob(os.path.join(base, "merged_mcts_samples.shard*.json"))):
        try:
            for s in json.load(open(f)).get("samples", []):
                if str(s.get("id")) not in seen:
                    seen.add(str(s.get("id")))
                    out.append(s)
        except (json.JSONDecodeError, OSError):
            pass
    return out


def classify(path: List[int], D: int) -> str:
    distinct = len(set(path))
    n_rep = len(path) - distinct
    n_skip = D - distinct
    if n_rep and n_skip:
        return "mix"
    if n_rep:
        return "loop"
    if n_skip:
        return "skip"
    return "full"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="~/polar_out/mcts_arc_mc")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--diff", type=int, default=1)
    ap.add_argument("--depth", type=int, default=D_DEFAULT)
    ap.add_argument("--n_options", type=int, default=4)
    ap.add_argument("--consistency", type=int, default=3)
    ap.add_argument("--routes_out", default=None,
                    help="write the discovered winners as a {id,type,path} route pool")
    ap.add_argument("--routes_max", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    D = args.depth
    full = list(range(D))
    samples = load_samples(args.data_root, args.model, args.diff)
    if not samples:
        print("no samples found", file=sys.stderr)
        return 1

    n = len(samples)
    n_full_ok = sum(1 for s in samples if float(s.get("initial_score", 0)) >= 1.0)
    prog_counter: Counter = Counter()
    kinds: Counter = Counter()
    n_with_valid = n_repaired = n_oracle = 0
    n_valid_total = n_eval_total = 0
    repair_paths: List[List[int]] = []
    exec_lens, distincts = [], []

    for s in samples:
        full_ok = float(s.get("initial_score", 0)) >= 1.0
        valid = [p for p in s.get("final_valid_transitions", []) if list(p) != full]
        n_valid_total += len(valid)
        n_eval_total += int(s.get("mcts_stats", {}).get("n_eval", 0))
        if valid:
            n_with_valid += 1
        if full_ok or valid:
            n_oracle += 1
        if not full_ok and valid:
            n_repaired += 1
            repair_paths.extend(valid)
        for p in valid:
            kinds[classify(list(p), D)] += 1
            prog_counter[tuple(p)] += 1
            exec_lens.append(len(p))
            distincts.append(len(set(p)))

    n_miss = n - n_full_ok
    guess = (1.0 / args.n_options) ** args.consistency
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    rep_kinds = Counter(classify(list(p), D) for p in repair_paths)

    print(f"=== MCTS on textual ARC (MC, k={args.consistency} consistency) ===")
    print(f"problems with results        : {n}")
    print(f"mean evals/problem           : {n_eval_total / n:.0f}")
    print(f"full-depth correct           : {n_full_ok}/{n} = {n_full_ok / n:.3f}"
          f"   (guessing floor {guess:.4f})")
    print(f"problems w/ a valid non-full : {n_with_valid}/{n} = {n_with_valid / n:.3f}")
    print(f"full-depth MISSES repaired   : {n_repaired}/{n_miss} = "
          f"{n_repaired / n_miss:.3f}" if n_miss else "no misses")
    print(f"oracle (full OR any program) : {n_oracle}/{n} = {n_oracle / n:.3f}"
          f"   (+{(n_oracle - n_full_ok) / n:.3f} over full depth)")
    print(f"valid non-full transitions   : {n_valid_total}"
          f"   unique programs {len(prog_counter)}")
    print(f"  composition (all valid)    : {dict(kinds.most_common())}")
    print(f"  composition (repairs only) : {dict(rep_kinds.most_common())}")
    rep_involving = sum(v for k, v in rep_kinds.items() if k in ("loop", "mix"))
    if repair_paths:
        print(f"  repairs involving repeats  : {rep_involving}/{len(repair_paths)} = "
              f"{rep_involving / len(repair_paths):.3f}")
    print(f"  mean exec len {mean(exec_lens):.1f} (full={D}), mean distinct "
          f"{mean(distincts):.1f}")
    print(f"  programs reused across problems: "
          f"{sum(1 for c in prog_counter.values() if c > 1)}/{len(prog_counter)}")

    if args.routes_out:
        pool = [{"id": "full", "type": "full", "path": full}]
        for i, (p, c) in enumerate(prog_counter.most_common(args.routes_max)):
            pool.append({"id": f"A{i:03d}", "type": classify(list(p), D),
                         "path": list(p), "n_problems": c})
        with open(os.path.expanduser(args.routes_out), "w") as f:
            json.dump(pool, f)
        print(f"[routes] wrote {len(pool)} routes -> {args.routes_out}")

    if args.out:
        res = {"n": n, "full_ok": n_full_ok, "with_valid": n_with_valid,
               "repaired": n_repaired, "misses": n_miss, "oracle": n_oracle,
               "valid_transitions": n_valid_total, "unique_programs": len(prog_counter),
               "kinds": dict(kinds), "repair_kinds": dict(rep_kinds),
               "guess_floor": guess, "mean_evals": n_eval_total / n}
        with open(os.path.expanduser(args.out), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
