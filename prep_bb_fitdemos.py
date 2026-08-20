"""Deterministic 10-demo fitdemos items for BIG-bench list_functions.

Unlike the math fitdemos construction (random same-dataset demos), list_functions
demos are SAME-LATENT-PROGRAM by construction: every example of subtask c### is an
input/output pair of the same list function, so the BIG-bench-default few-shot
setting is exactly the ARC demo structure, with verified golds.

Everything is deterministic -- no rng anywhere:
  demos      = the first 10 examples in task.json file order
  fit items  = leave-one-demo-out over those 10 (context = the other 9, file order)
  test items = examples 10..13 (4 held-out queries, all 10 demos as context)

Rendering follows the BIG-bench default spirit (the subtask's own task_prefix, Q:/A:
example rendering) but demo answers echo the immediate prefill ("The final answer is
\\boxed{...}") exactly as in prep_math_fitdemos.py, so the in-context pattern primes
the single-step format.

  python prep_bb_fitdemos.py --data_dir data/list_functions --sample 1
"""
import argparse, glob, hashlib, json, os, sys


def render(task_prefix, demos, query):
    parts = [task_prefix, ""]
    for q, a in demos:
        parts.append(f"Q: {q}")
        parts.append(f"A: The final answer is \\boxed{{{a}}}")
        parts.append("")
    parts.append(f"Q: {query}")
    return "\n".join(parts)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/list_functions")
    ap.add_argument("--k_demos", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=4)
    ap.add_argument("--out_prefix", default=None,
                    help="default data/bb_fitdemos_lf_k{k_demos}")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args(argv)

    prefix = args.out_prefix or f"data/bb_fitdemos_lf_k{args.k_demos}"
    files = sorted(glob.glob(os.path.join(args.data_dir, "c*.json")))
    if not files:
        raise SystemExit(f"no subtask files in {args.data_dir}")

    fit_rows, test_rows = [], []
    qchars, skipped = [], 0
    for f in files:
        d = json.load(open(f))
        func = os.path.basename(f).split(".")[0]
        tp = d.get("task_prefix", "").strip()
        exs = [(str(e["input"]).strip(), str(e["target"]).strip())
               for e in d["examples"]]
        if len(exs) < args.k_demos + args.n_test:
            skipped += 1
            continue
        if any("{" in a or "}" in a or not a for _, a in exs):
            skipped += 1
            continue
        demos = exs[: args.k_demos]
        tests = exs[args.k_demos: args.k_demos + args.n_test]
        for i in range(args.k_demos):
            ctx = demos[:i] + demos[i + 1:]
            q = render(tp, ctx, demos[i][0])
            qchars.append(len(q))
            fit_rows.append({"id": f"{func}-fit{i}-ord0", "pid": func,
                             "role": f"fit{i}", "ord": 0,
                             "question": q, "answer": demos[i][1]})
        for j, (qin, gold) in enumerate(tests):
            q = render(tp, demos, qin)
            qchars.append(len(q))
            test_rows.append({"id": f"{func}-test{j}-ord0", "pid": func,
                              "role": "test", "ord": 0,
                              "question": q, "answer": gold})

    outs = {f"{prefix}_fit.jsonl": fit_rows, f"{prefix}_test.jsonl": test_rows}
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for path, rs in outs.items():
        with open(path, "w") as fh:
            for r in rs:
                fh.write(json.dumps(r) + "\n")
        print(f"[out] {len(rs):5d} rows  sha256:{sha256(path)}  {path}",
              file=sys.stderr)
    med = sorted(qchars)[len(qchars) // 2]
    print(f"[src] {len(files)} subtasks, {skipped} skipped", file=sys.stderr)
    print(f"[len] prompt chars median {med}, max {max(qchars)}", file=sys.stderr)
    glens = [len(r["answer"]) for r in test_rows]
    print(f"[gold] test answer chars median {sorted(glens)[len(glens)//2]}, "
          f"max {max(glens)}", file=sys.stderr)
    for r in (fit_rows[: args.sample] + test_rows[: args.sample]):
        print("\n" + "=" * 78 + f"\nid={r['id']} gold={r['answer']}\n{r['question']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
