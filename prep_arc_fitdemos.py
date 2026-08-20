"""Leave-one-demo-out fit items for per-problem path selection in the 3-demo format.

The one-shot transfer test (prep_arc_oneshot.py) fitted paths on demos with a ONE-demo
context, which does not match the 3-demo inference format the fixed-route numbers
(A020 .475 etc.) were measured in. Here, for each task kept in the corresponding
`arc1-*-mc.jsonl` file, every demonstration in turn becomes the query while ALL the
other demonstrations form the context:

  {task}-fit0 : context d1..dk minus d0, query d0.input, gold d0.output
  {task}-fit1 : context d1..dk minus d1, ...

so fit prompts have k-1 in-context pairs against the test item's k -- the closest
possible format match. Demo answers ship with the puzzle, so nothing here touches a
test label.

Each fit item carries --variants option orderings (default 8, gold in each slot exactly
twice) instead of the 3 used before: more trials per demo -> a less noisy per-path
P(gold) estimate for selection. With 4 options there are 24 distinct orderings, so 8
unique ones always exist.

  python prep_arc_fitdemos.py --split evaluation --data_dir <ARC>/data \
      --mc_file data/arc1-eval-mc.jsonl --out data/arc1-fitdemos-eval.jsonl
"""
import argparse, json, os, random, sys
from collections import Counter

from prep_arc import LETTERS, build_question, cells, fetch_tasks, make_distractors, shape


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="evaluation", choices=["training", "evaluation"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--mc_file", default="data/arc1-eval-mc.jsonl",
                    help="the 3-demo MC file whose kept tasks define which tasks (and "
                         "which filtering) these fit items must align with")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_options", type=int, default=4)
    ap.add_argument("--variants", type=int, default=8,
                    help="option orderings per fit item (gold slot balanced)")
    ap.add_argument("--max_demos", type=int, default=4,
                    help="cap on fit items per task (first N demos), to bound cost")
    ap.add_argument("--newline_rows", action="store_true")
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args(argv)

    keep = [json.loads(l) for l in open(args.mc_file)]
    keep_ids = {r["task_id"] for r in keep}
    prefix = keep[0]["id"].split("-")[0]
    out_path = args.out or f"data/arc1-fitdemos-{'train' if args.split == 'training' else 'eval'}.jsonl"

    tasks = {tid: t for tid, t in fetch_tasks(args.split, args.data_dir) if tid in keep_ids}
    print(f"[src] {len(tasks)}/{len(keep_ids)} kept tasks matched in ARC-AGI-1/{args.split}",
          file=sys.stderr)

    n_opt, n_var = args.n_options, args.variants
    recs, n_nodist = [], 0
    qchars, gold_letters, per_task = [], Counter(), Counter()

    for tid in sorted(tasks):
        task = tasks[tid]
        demos = [(p["input"], p["output"]) for p in task["train"]]
        grids = [g for pair in demos for g in pair] + [task["test"][0]["input"],
                                                       task["test"][0]["output"]]
        palette = sorted({v for g in grids for row in g for v in row})
        for i, (q_in, gold) in enumerate(demos[: args.max_demos]):
            if len(demos) < 2:
                break
            ctx = demos[:i] + demos[i + 1:]
            rng = random.Random(f"{args.seed}:{tid}:fit{i}")
            dis = make_distractors(gold, q_in, [d[1] for d in ctx], n_opt - 1, rng,
                                   palette=palette)
            if len(dis) < n_opt - 1:
                n_nodist += 1
                continue
            # gold slot balanced: each of the 4 positions exactly n_var/4 times
            slots = (list(range(n_opt)) * ((n_var + n_opt - 1) // n_opt))[:n_var]
            rng.shuffle(slots)
            used, variants = set(), []
            for slot in slots:
                for _ in range(200):
                    others = [g for g, _ in dis]
                    rng.shuffle(others)
                    opts = others[:slot] + [gold] + others[slot:]
                    key = json.dumps(opts)
                    if key not in used:
                        used.add(key)
                        break
                variants.append({"question": build_question(ctx, q_in, opts,
                                                            newline_rows=args.newline_rows,
                                                            legend=args.legend),
                                 "answer": LETTERS[slot]})
                gold_letters[LETTERS[slot]] += 1
                qchars.append(len(variants[-1]["question"]))
            recs.append({"id": f"{prefix}-{tid}-fit{i}", "task_id": tid,
                         "role": f"fit{i}", "question": variants[0]["question"],
                         "answer": variants[0]["answer"], "variants": variants,
                         "n_ctx_demos": len(ctx), "gold_shape": list(shape(gold)),
                         "distractor_kinds": [k for _, k in dis]})
            per_task[tid] += 1

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    tot = sum(gold_letters.values()) or 1
    print(f"[out] {len(recs)} fit items over {len(per_task)} tasks -> {out_path}",
          file=sys.stderr)
    print(f"[fit] items/task: {dict(Counter(per_task.values()))}   "
          f"variants/item={n_var}   dropped(no distractors)={n_nodist}", file=sys.stderr)
    print(f"[mc] gold-letter balance "
          f"{ {L: round(gold_letters[L] / tot, 3) for L in LETTERS[:n_opt]} }",
          file=sys.stderr)
    print(f"[len] question chars: median {med(qchars)}, max {max(qchars) if qchars else 0}",
          file=sys.stderr)
    for r in recs[: args.sample]:
        print("\n" + "=" * 78 + f"\nid={r['id']} ctx_demos={r['n_ctx_demos']} "
              f"answer={r['answer']}\n{r['question']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
