"""Few-shot demo-fitting items for math (the ARC fitdemos configuration on GSM).

Per target problem T, sample k demo problems FROM THE SAME DATASET (gold answers
known -- nothing here touches a target label) and emit:

  {pid}-test-ord{j} : all k demos in context, query = T's question   (decode + score)
  {pid}-fit{i}-ord{j}: context = demos minus d_i, query = d_i        (gold evidence)

so fit prompts have k-1 in-context examples against the test item's k -- the same
deliberate closest-possible format match as prep_arc_fitdemos.py. Orderings are
FLATTENED into separate rows (ord0 = natural, ord1 = a distinct permutation), so the
math path of compare_programs.py needs no variants machinery; aggregation happens in
cmp_math.py. A third file holds the raw target questions for the zero-shot control.

  python prep_math_fitdemos.py --problems data/gsm1k.jsonl --dataset_tag gsm1k \
      --select first --sample 2
  python prep_math_fitdemos.py --problems data/gsm8k-test.jsonl --dataset_tag gsm8k \
      --select seed --sample 2
"""
import argparse, hashlib, json, os, random, sys
from collections import Counter


def canonical_answer(a) -> str:
    """Bare final answer: '#### 18' solutions -> '18'; strip commas/spaces/$."""
    s = str(a)
    if "####" in s:
        s = s.split("####")[-1]
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.endswith("."):
        s = s[:-1]
    return s


def render(demos, target_q: str) -> str:
    """Demo answers echo the immediate prefill's phrasing ('The final answer is
    \\boxed{N}') so the in-context pattern primes the single-step format."""
    parts = ["Here are worked examples:", ""]
    for dq, da in demos:
        parts.append(f"Q: {dq}")
        parts.append(f"A: The final answer is \\boxed{{{da}}}")
        parts.append("")
    parts.append("Now solve this problem:")
    parts.append("")
    parts.append(f"Q: {target_q}")
    return "\n".join(parts)


def orderings(seq, n, rng):
    """n distinct orderings of seq, the first being the natural one."""
    outs, seen = [list(seq)], {tuple(range(len(seq)))}
    idx = list(range(len(seq)))
    for _ in range(200):
        if len(outs) >= n:
            break
        rng.shuffle(idx)
        key = tuple(idx)
        if key not in seen:
            seen.add(key)
            outs.append([seq[i] for i in idx])
    return outs[:n]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True, help="{id, question, answer} jsonl")
    ap.add_argument("--dataset_tag", required=True, help="e.g. gsm8k / gsm1k")
    ap.add_argument("--n_targets", type=int, default=200)
    ap.add_argument("--select", default="first", choices=["first", "seed"],
                    help="'first' = first n_targets rows (gsm1k: matches the "
                         "route_xfer slice); 'seed' = seeded sample (gsm8k)")
    ap.add_argument("--target_ids_file", default=None,
                    help="optional: file with one problem id per line; overrides "
                         "--select for forced overlap with a prior evaluated set")
    ap.add_argument("--k_demos", type=int, default=3)
    ap.add_argument("--orderings", type=int, default=2,
                    help="demo-order permutations per item (ord0 = natural)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out_prefix", default=None,
                    help="default data/math_fitdemos_{dataset_tag}")
    ap.add_argument("--sample", type=int, default=0,
                    help="print the first N rendered fit+test prompts to stderr")
    args = ap.parse_args(argv)

    prefix = args.out_prefix or f"data/math_fitdemos_{args.dataset_tag}"

    rows = [json.loads(l) for l in open(args.problems) if l.strip()]
    probs = []
    for i, p in enumerate(rows):
        pid = str(p.get("id", p.get("problem_id", i)))
        q = str(p.get("question") or p.get("problem") or p.get("prompt") or "").strip()
        gold = canonical_answer(p.get("answer", p.get("gt_ans", "")))
        if not q or not gold or "}" in gold or "{" in gold:
            print(f"[skip] unusable problem {pid!r} (gold={gold!r})", file=sys.stderr)
            continue
        probs.append((pid, q, gold))
    byid = {pid: (q, g) for pid, q, g in probs}
    print(f"[src] {len(probs)}/{len(rows)} usable problems from {args.problems}",
          file=sys.stderr)

    if args.target_ids_file:
        want = [l.strip() for l in open(args.target_ids_file) if l.strip()]
        targets = [t for t in want if t in byid]
        if len(targets) < len(want):
            print(f"[warn] {len(want) - len(targets)} requested target ids not found",
                  file=sys.stderr)
    elif args.select == "first":
        targets = [pid for pid, _, _ in probs[: args.n_targets]]
    else:
        targets = [pid for pid, _, _ in
                   random.Random(args.seed).sample(probs, args.n_targets)]
    tset = set(targets)
    # demos come from the non-target remainder: no target's gold ever appears in
    # another target's prompt
    demo_pool = [pid for pid, _, _ in probs if pid not in tset]
    if len(demo_pool) < args.k_demos:
        raise SystemExit("demo pool too small")
    print(f"[targets] {len(targets)} targets, demo pool {len(demo_pool)}",
          file=sys.stderr)

    fit_rows, test_rows, target_rows = [], [], []
    qchars = []
    for pid in targets:
        tq, tgold = byid[pid]
        rng = random.Random(f"{args.seed}:{pid}:demos")
        demo_ids = rng.sample(demo_pool, args.k_demos)
        demos = [(byid[d][0], byid[d][1]) for d in demo_ids]

        target_rows.append({"id": pid, "question": tq, "answer": tgold})

        tord = random.Random(f"{args.seed}:{pid}:testord")
        for j, order in enumerate(orderings(list(range(args.k_demos)),
                                            args.orderings, tord)):
            qtext = render([demos[i] for i in order], tq)
            qchars.append(len(qtext))
            test_rows.append({"id": f"{pid}-test-ord{j}", "pid": pid, "role": "test",
                              "ord": j, "demo_ids": [demo_ids[i] for i in order],
                              "question": qtext, "answer": tgold})

        for i in range(args.k_demos):
            ctx = [demos[m] for m in range(args.k_demos) if m != i]
            ctx_ids = [demo_ids[m] for m in range(args.k_demos) if m != i]
            ford = random.Random(f"{args.seed}:{pid}:fit{i}ord")
            for j, order in enumerate(orderings(list(range(len(ctx))),
                                                args.orderings, ford)):
                qtext = render([ctx[m] for m in order], demos[i][0])
                qchars.append(len(qtext))
                fit_rows.append({"id": f"{pid}-fit{i}-ord{j}", "pid": pid,
                                 "role": f"fit{i}", "ord": j,
                                 "demo_ids": [ctx_ids[m] for m in order],
                                 "query_demo_id": demo_ids[i],
                                 "question": qtext, "answer": demos[i][1]})

    outs = {f"{prefix}_fit.jsonl": fit_rows, f"{prefix}_test.jsonl": test_rows,
            f"{prefix}_targets.jsonl": target_rows}
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for path, rs in outs.items():
        with open(path, "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(f"[out] {len(rs):5d} rows  sha256:{sha256(path)}  {path}",
              file=sys.stderr)

    med = sorted(qchars)[len(qchars) // 2]
    print(f"[len] prompt chars median {med}, max {max(qchars)}", file=sys.stderr)
    # sanity: demo/target disjointness and gold-length profile
    assert all(r["pid"] not in r["demo_ids"] for r in fit_rows + test_rows)
    glens = Counter(len(r["answer"]) for r in target_rows)
    print(f"[gold] answer char-length histogram {dict(sorted(glens.items()))}",
          file=sys.stderr)

    for r in (fit_rows[: args.sample] + test_rows[: args.sample]):
        print("\n" + "=" * 78 + f"\nid={r['id']} gold={r['answer']}\n{r['question']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
