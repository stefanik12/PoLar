"""Lucky-guess control for MCTS discovery on the multiple-choice ARC set.

A forced-choice program always emits a legal letter, so a program that got lucky on
the k option orderings MCTS scored it on will be recorded as "valid". This re-scores
every discovered program on the k HELD-OUT orderings in `verify_variants` (built by
prep_arc.py, disjoint from the ones MCTS saw). A genuine solver survives; a guess
survives at (1/n_options)**k.

Reports the survival rate for discovered programs and, as the null, the survival rate
for programs that MCTS scored as INCORRECT on the same problems -- so the false-positive
floor is measured, not assumed.

  python verify_arc_programs.py --problems data/arc1-train-mc.jsonl \
      --data_root ~/polar_out/mcts_arc_mc --out ~/polar_out/arc_verify.json
"""
import argparse, json, os, random, sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", default="data/arc1-train-mc.jsonl")
    ap.add_argument("--data_root", default="~/polar_out/mcts_arc_mc")
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--diff", type=int, default=1)
    ap.add_argument("--choice_letters", default="ABCD")
    ap.add_argument("--max_per_problem", type=int, default=3,
                    help="cap discovered programs re-tested per problem")
    ap.add_argument("--n_null", type=int, default=1,
                    help="MCTS-incorrect programs per problem to re-test as the null")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="~/polar_out/arc_verify.json")
    args = ap.parse_args(argv)

    import arc_mc
    from analyze_arc_mcts import load_samples
    from generate_mcts import PathModel, load_problems

    log = lambda *a: print(*a, flush=True)
    probs = {str(p.get("id")): p for p in load_problems(args.problems)}
    samples = load_samples(args.data_root, args.model_path, args.diff)
    if args.limit:
        samples = samples[: args.limit]
    samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard_id]

    pm = PathModel(args.model_path, device="cuda", immediate=True,
                   choice_letters=args.choice_letters)
    D = pm.depth
    full = list(range(D))
    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []

    for s in samples:
        pid = str(s.get("id"))
        p = probs.get(pid)
        if not p or not p.get("verify_variants"):
            continue
        vv = p["verify_variants"]
        disc = [list(x) for x in s.get("final_valid_transitions", []) if list(x) != full]
        rng.shuffle(disc)
        inval = [list(x) for x in s.get("final_invalid_transitions", []) if list(x) != full]
        rng.shuffle(inval)
        todo = ([("discovered", q) for q in disc[: args.max_per_problem]]
                + [("null", q) for q in inval[: args.n_null]])
        for group, path in todo:
            ok, desc, picks = arc_mc.score_variants(pm, vv, path, args.choice_letters,
                                                    pm.letter_ids)
            rows.append({"id": pid, "group": group, "path": path, "survived": bool(ok),
                         "picks": picks, "desc": desc,
                         "n_rep": len(path) - len(set(path)),
                         "n_skip": D - len(set(path))})
            log(f"  {pid} {group} exec={len(path)} rep={rows[-1]['n_rep']} "
                f"skip={rows[-1]['n_skip']} {desc} survived={ok}")

    def rate(g):
        sub = [r for r in rows if r["group"] == g]
        return (sum(r["survived"] for r in sub), len(sub))

    d_ok, d_n = rate("discovered")
    z_ok, z_n = rate("null")
    guess = (1.0 / len(args.choice_letters)) ** len(
        next((p["verify_variants"] for p in probs.values() if p.get("verify_variants")), [1]))
    log("\n=== held-out-ordering survival ===")
    if d_n:
        log(f"discovered ('valid') programs : {d_ok}/{d_n} = {d_ok / d_n:.3f}")
    if z_n:
        log(f"MCTS-incorrect programs (null): {z_ok}/{z_n} = {z_ok / z_n:.3f}")
    log(f"uniform-guessing expectation  : {guess:.4f}")

    out = os.path.expanduser(args.out)
    if args.num_shards > 1:
        out = out.replace(".json", f".shard{args.shard_id}.json")
    with open(out, "w") as f:
        json.dump({"rows": rows, "discovered": [d_ok, d_n], "null": [z_ok, z_n],
                   "guess": guess}, f)
    log(f"[out] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
