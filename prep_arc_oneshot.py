"""One-shot ARC items for the within-task program-transfer test.

For each task we take the first two demonstration pairs A and B plus the test pair T,
and emit FOUR one-shot multiple-choice items (every prompt has exactly one in-context
pair, so the fit items and the test items share an identical prompt shape):

  {task}-fitB : context A, query B.input, gold B.output     <- program "training" target
  {task}-fitA : context B, query A.input, gold A.output      <- program "training" target
  {task}-testA: context A, query T.input, gold T.output      <- application
  {task}-testB: context B, query T.input, gold T.output      <- application

The point: a demonstration's answer is KNOWN at inference time, so programs can be
fitted on fitA/fitB without ever touching the test label. Whether a program that fits
both demos then corrects T is a deployable route-selection procedure, not an oracle.

  python prep_arc_oneshot.py --split training --out data/arc1-oneshot-train.jsonl
"""
import argparse, json, os, random, sys
from collections import Counter
from typing import List

from prep_arc import (LETTERS, build_question, cells, fetch_tasks, make_distractors,
                      shape)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="training", choices=["training", "evaluation"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_options", type=int, default=4)
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--verify_variants", type=int, default=3)
    ap.add_argument("--max_cells", type=int, default=200)
    ap.add_argument("--tight_distractors", action="store_true")
    ap.add_argument("--newline_rows", action="store_true")
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args(argv)

    prefix = "arc1t" if args.split == "training" else "arc1e"
    out_path = args.out or (f"data/arc1-oneshot-"
                            f"{'train' if args.split == 'training' else 'eval'}.jsonl")

    tasks = fetch_tasks(args.split, args.data_dir)
    if args.limit:
        tasks = tasks[: args.limit]

    n_few = n_big = n_nodist = 0
    recs: List[dict] = []
    roles_kept: Counter = Counter()
    gold_letters: Counter = Counter()
    qchars: List[int] = []

    for tid, task in tasks:
        if len(task["train"]) < 2:
            n_few += 1
            continue
        A = (task["train"][0]["input"], task["train"][0]["output"])
        B = (task["train"][1]["input"], task["train"][1]["output"])
        T = (task["test"][0]["input"], task["test"][0]["output"])
        grids = [A[0], A[1], B[0], B[1], T[0], T[1]]
        if args.max_cells and max(cells(g) for g in grids) > args.max_cells:
            n_big += 1
            continue

        # (role, context pair, query input, gold output)
        jobs = [("fitB", A, B[0], B[1]), ("fitA", B, A[0], A[1]),
                ("testA", A, T[0], T[1]), ("testB", B, T[0], T[1])]
        built = []
        for role, ctx, q_in, gold in jobs:
            # Same rng stream per (task, role) so items are reproducible independently.
            rng = random.Random(f"{args.seed}:{tid}:{role}")
            palette = sorted({v for g in grids for row in g for v in row})
            dis = make_distractors(gold, q_in, [ctx[1]], args.n_options - 1, rng,
                                   tight=args.tight_distractors, palette=palette)
            if len(dis) < args.n_options - 1:
                break
            n_opt = args.n_options
            n_var = min(args.variants, n_opt)
            slots = rng.sample(range(n_opt), n_var)
            used = set()
            variants, verify = [], []

            def mk(slot):
                others = [g for g, _ in dis]
                rng.shuffle(others)
                opts = others[:slot] + [gold] + others[slot:]
                used.add(json.dumps(opts))
                v = {"question": build_question([ctx], q_in, opts,
                                                newline_rows=args.newline_rows,
                                                legend=args.legend),
                     "answer": LETTERS[slot]}
                qchars.append(len(v["question"]))
                return v

            for slot in slots:
                variants.append(mk(slot))
                gold_letters[LETTERS[slot]] += 1
            rest = [s for s in range(n_opt) if s not in slots] + list(slots)
            tries = 0
            while len(verify) < args.verify_variants and tries < 200:
                tries += 1
                slot = rest[len(verify) % len(rest)]
                others = [g for g, _ in dis]
                rng.shuffle(others)
                if json.dumps(others[:slot] + [gold] + others[slot:]) in used:
                    continue
                verify.append(mk(slot))

            built.append({"id": f"{prefix}-{tid}-{role}", "task_id": tid, "role": role,
                          "question": variants[0]["question"],
                          "answer": variants[0]["answer"], "variants": variants,
                          "verify_variants": verify, "n_demos": 1,
                          "gold_shape": list(shape(gold)),
                          "distractor_kinds": [k for _, k in dis]})
        if len(built) != 4:
            n_nodist += 1
            continue
        recs.extend(built)
        for b in built:
            roles_kept[b["role"]] += 1

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    tot = sum(gold_letters.values()) or 1
    print(f"[out] {len(recs)} items ({len(recs) // 4} tasks x 4 roles) -> {out_path}",
          file=sys.stderr)
    print(f"[drop] {n_few} tasks with <2 demos; {n_big} over --max_cells; "
          f"{n_nodist} lacking distractors on some role", file=sys.stderr)
    print(f"[roles] {dict(roles_kept)}", file=sys.stderr)
    print(f"[mc] gold-letter balance "
          f"{ {L: round(gold_letters[L] / tot, 3) for L in LETTERS[:args.n_options]} }",
          file=sys.stderr)
    print(f"[len] question chars: median {med(qchars)}, max {max(qchars) if qchars else 0}",
          file=sys.stderr)
    for r in recs[: args.sample]:
        print("\n" + "=" * 78 + f"\nid={r['id']} role={r['role']} answer={r['answer']}",
              file=sys.stderr)
        print(r["question"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
