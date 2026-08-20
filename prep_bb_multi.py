"""Deterministic 10-demo fitdemos items across ALL BIG-bench JSON tasks.

One unit per top-level task in bigbench/benchmark_tasks: the task's direct task.json
if it carries usable examples, else its first (alphabetical) usable subtask. Both
generative and multiple-choice JSON tasks are included with ONE machinery:

  generative  target = the target string (first, if a list of acceptable answers)
  mc          target = the argmax key of target_scores; the choices are rendered
              into the prompt BIG-bench-style ("  choice: ...") so exact-match
              generation of the correct choice is well-posed

Filters (a unit is kept only if): >= k_demos + n_test examples; every used target
non-empty, <= --max_gold_chars, and brace-free; the longest rendered prompt
<= --max_prompt_chars. Everything is deterministic: demos = first 10 usable
examples, test = the next 4, natural ordering only.

  python prep_bb_multi.py --json_dir <dir with <task>__....json files> --stats_only
"""
import argparse, glob, hashlib, json, os, sys
from collections import defaultdict


def render(task_prefix, demos, query):
    parts = ([task_prefix, ""] if task_prefix else [])
    for q, a in demos:
        parts.append(f"Q: {q}")
        parts.append(f"A: The final answer is \\boxed{{{a}}}")
        parts.append("")
    parts.append(f"Q: {query}")
    return "\n".join(parts)


def usable_examples(d, max_gold):
    """Yield (input_with_choices, target) pairs; None if the file isn't a JSON task."""
    exs = d.get("examples")
    if not isinstance(exs, list) or not exs or not isinstance(exs[0], dict):
        return None
    out = []
    for e in exs:
        q = str(e.get("input", "")).strip()
        if not q:
            continue
        if "target_scores" in e:
            ts = e["target_scores"]
            if not isinstance(ts, dict) or not ts:
                continue
            gold = max(sorted(ts), key=lambda k: ts[k])
            q = q + "".join(f"\n  choice: {c}" for c in sorted(ts))
        else:
            t = e.get("target")
            if isinstance(t, list):
                t = t[0] if t else ""
            gold = str(t).strip()
        gold = str(gold).strip()
        if not gold or len(gold) > max_gold or "{" in gold or "}" in gold:
            continue
        out.append((q, gold))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json_dir", required=True,
                    help="dir of downloaded task jsons named <task>__[<subpath>__]task-ish.json; "
                         "'<task>__main.json'-style direct files sort before subtasks")
    ap.add_argument("--k_demos", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=4)
    ap.add_argument("--max_gold_chars", type=int, default=60)
    ap.add_argument("--max_prompt_chars", type=int, default=6000)
    ap.add_argument("--max_tasks", type=int, default=None,
                    help="deterministic subsample: keep the first N usable tasks")
    ap.add_argument("--out_prefix", default="data/bb_multi_k10")
    ap.add_argument("--stats_only", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args(argv)

    by_task = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.json_dir, "*.json"))):
        base = os.path.basename(f)[:-5]
        task = base.split("__")[0]
        # direct files ("<task>" with no subpath) first, then subtasks alphabetically
        by_task[task].append((base.count("__"), base, f))

    need = args.k_demos + args.n_test
    fit_rows, test_rows, meta = [], [], {}
    n_no_examples = n_too_few = n_filtered = 0
    for task in sorted(by_task):
        unit = None
        for _, _, f in sorted(by_task[task]):
            try:
                d = json.load(open(f))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            exs = usable_examples(d, args.max_gold_chars)
            if exs is None:
                n_no_examples += 1
                continue
            if len(exs) < need:
                n_too_few += 1
                continue
            tp = str(d.get("task_prefix", "") or "").strip()
            demos, tests = exs[: args.k_demos], exs[args.k_demos: need]
            longest = max(len(render(tp, demos, q)) for q, _ in tests)
            if longest > args.max_prompt_chars:
                n_filtered += 1
                continue
            unit = (f, d, tp, demos, tests)
            break
        if unit is None:
            continue
        f, d, tp, demos, tests = unit
        mc = "target_scores" in json.dumps(d.get("examples", [])[:1])
        meta[task] = {"source": os.path.basename(f), "type": "mc" if mc else "gen",
                      "keywords": d.get("keywords", []),
                      "n_examples": len(d.get("examples", []))}
        for i in range(args.k_demos):
            ctx = demos[:i] + demos[i + 1:]
            fit_rows.append({"id": f"{task}-fit{i}-ord0", "pid": task,
                             "role": f"fit{i}", "ord": 0,
                             "question": render(tp, ctx, demos[i][0]),
                             "answer": demos[i][1]})
        for j, (qin, gold) in enumerate(tests):
            test_rows.append({"id": f"{task}-test{j}-ord0", "pid": task,
                              "role": "test", "ord": 0,
                              "question": render(tp, demos, qin), "answer": gold})
        if args.max_tasks and len(meta) >= args.max_tasks:
            break

    n_units = len(meta)
    n_mc = sum(1 for m in meta.values() if m["type"] == "mc")
    print(f"[units] {n_units} tasks usable ({n_mc} mc / {n_units - n_mc} generative); "
          f"skipped: {n_no_examples} non-JSON-task files, {n_too_few} too-few-examples, "
          f"{n_filtered} prompt-too-long", file=sys.stderr)
    print(f"[cost] per 96-route pool: fit forwards {len(fit_rows) * 96:,}, "
          f"test decodes {len(test_rows) * 96:,} "
          f"(total {(len(fit_rows) + len(test_rows)) * 96:,})", file=sys.stderr)
    if args.stats_only:
        return 0

    outs = {f"{args.out_prefix}_fit.jsonl": fit_rows,
            f"{args.out_prefix}_test.jsonl": test_rows,
            f"{args.out_prefix}_meta.json": meta}
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    for path, rs in outs.items():
        with open(path, "w") as fh:
            if path.endswith(".json"):
                json.dump(rs, fh, indent=0)
            else:
                for r in rs:
                    fh.write(json.dumps(r) + "\n")
        n = len(rs)
        print(f"[out] {n:6d} rows  sha256:{sha256(path)}  {path}", file=sys.stderr)
    for r in (fit_rows[: args.sample] + test_rows[: args.sample]):
        print("\n" + "=" * 78 + f"\nid={r['id']} gold={r['answer']!r}\n{r['question'][:900]}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
