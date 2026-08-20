"""Build a TEXTUAL ARC-AGI problem set in the {id, question, answer} jsonl schema
that compare_programs.py / generate_mcts.py expect.

Data construction follows InternLM/ARC-VL (arXiv 2511.15703) where ARC-VL actually
defines anything:
  * source      = fchollet/ARC-AGI task JSONs, one file per task
  * protocol    = all of data["train"] as demo pairs + data["test"][0] as the query
                  (this is why their eval set is exactly 400 items)
  * text render = Python str() of the nested list, e.g. "[[0, 1, 0], [0, 1, 1]]"
  * prompt      = the Appendix-A text-only wording, reproduced verbatim below
ARC-VL has no augmentation / split / serialization code, so there is nothing else of
theirs to reproduce.

What is NEW here (ARC-VL generates the whole grid free-form and scores it with a
gpt-4o-mini judge; neither works in this project's forced single-step regime on an
offline cluster):
  * MULTIPLE CHOICE with generated distractor grids -> the answer is one letter, which
    fits the existing `--immediate` scaffold and can be scored programmatically.
  * k OPTION-ORDER VARIANTS per task, gold in a different position in each. A program
    counts as correct only if it picks the gold in ALL k variants, which drops the
    uniform-guessing pass rate from 1/n_options to (1/n_options)**k and gives a
    constant-letter program a pass rate of exactly 0.

Usage:
  python prep_arc.py --split training   --out data/arc1-train-mc.jsonl
  python prep_arc.py --split evaluation --out data/arc1-eval-mc.jsonl
  python prep_arc.py --split evaluation --format freeform --out data/arc1-eval-ff.jsonl
"""
import argparse, io, json, os, random, sys, tarfile, urllib.request
from collections import Counter
from typing import Dict, List, Optional, Tuple

Grid = List[List[int]]

TARBALL = "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.tar.gz"

# ARC-VL Appendix A, "Prompt for Text-only Reasoning in ARC-AGI" (verbatim).
PROMPT_HEAD = ("I will provide you with several input and output matrices. You need to "
               "find the matrix-changing rule from it and apply it to the new input.")
# ARC-VL method.py:59 -- their only colour legend. Optional here (--legend).
LEGEND = ("Each value in the matrix represents a colour: [0:black; 1:blue; 2:red; "
          "3:green; 4:yellow; 5:grey; 6:pink; 7:orange; 8:light blue; 9:brown].")

LETTERS = "ABCDEFGH"


# ---------------------------------------------------------------------------
# source data
# ---------------------------------------------------------------------------

def fetch_tasks(split: str, data_dir: Optional[str]) -> List[Tuple[str, dict]]:
    """Return [(task_id, task_json)] for an ARC-AGI-1 split, sorted by task id.

    Reads a local checkout if --data_dir is given, else downloads the repo tarball
    (452 KB) into memory. Sorted so the output file is reproducible.
    """
    if data_dir:
        root = os.path.join(data_dir, split)
        names = sorted(n for n in os.listdir(root) if n.endswith(".json"))
        return [(n[:-5], json.load(open(os.path.join(root, n)))) for n in names]
    raw = urllib.request.urlopen(TARBALL, timeout=120).read()
    out = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for m in tf.getmembers():
            parts = m.name.split("/")
            if len(parts) >= 4 and parts[1] == "data" and parts[2] == split and m.isfile():
                out.append((parts[3][:-5], json.load(tf.extractfile(m))))
    return sorted(out, key=lambda x: x[0])


# ---------------------------------------------------------------------------
# text rendering  (ARC-VL: bare str() of the nested list)
# ---------------------------------------------------------------------------

def grid_to_text(g: Grid, newline_rows: bool = False) -> str:
    if newline_rows:
        return "[" + ",\n ".join(str(r) for r in g) + "]"
    return str(g)


def cells(g: Grid) -> int:
    return len(g) * len(g[0]) if g and g[0] else 0


def shape(g: Grid) -> Tuple[int, int]:
    return (len(g), len(g[0]) if g and g[0] else 0)


# ---------------------------------------------------------------------------
# distractors
# ---------------------------------------------------------------------------

def _flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def _flip_v(g: Grid) -> Grid:
    return [list(row) for row in g[::-1]]


def _rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def _transpose(g: Grid) -> Grid:
    return [list(r) for r in zip(*g)]


def _rot90(g: Grid) -> Grid:
    return [list(r) for r in zip(*g[::-1])]


def _swap_colors(g: Grid, rng: random.Random) -> Optional[Grid]:
    """Swap the two most frequent non-zero colours (falls back to any two present)."""
    cnt = Counter(v for row in g for v in row)
    nz = [c for c, _ in cnt.most_common() if c != 0]
    pool = nz if len(nz) >= 2 else [c for c, _ in cnt.most_common()]
    if len(pool) < 2:
        return None
    a, b = pool[0], pool[1]
    return [[b if v == a else (a if v == b else v) for v in row] for row in g]


def _recolor(g: Grid, rng: random.Random,
             palette: Optional[List[int]] = None) -> Optional[Grid]:
    """Replace one present colour with another.

    With `palette` (the colours occurring anywhere in the task) the substitute is drawn
    from colours the task actually uses, so the option cannot be eliminated just by
    spotting a colour that appears nowhere in the demos -- the free elimination the
    data audit found in ~25% of items. Without it, any absent colour is fair game.
    """
    present = sorted({v for row in g for v in row})
    src = [c for c in present if c != 0] or present
    if palette:
        cand = [c for c in palette if c not in present]
    else:
        cand = [c for c in range(10) if c not in present]
    if not cand or not src:
        return None
    a, b = rng.choice(src), rng.choice(cand)
    return [[b if v == a else v for v in row] for row in g]


def _corrupt(g: Grid, rng: random.Random, frac: float = 0.06,
             cap: Optional[int] = None) -> Optional[Grid]:
    """Perturb a few cells to another colour that already occurs in the grid.

    `cap` bounds the number of changed cells: heavy corruption reads as obvious noise
    (it breaks the grid's visible structure) and is rejectable without solving the task,
    so small deltas are the harder and more useful distractors.
    """
    present = sorted({v for row in g for v in row})
    if len(present) < 2:
        return None
    n = max(1, round(frac * cells(g)))
    if cap:
        n = min(n, cap)
    out = [list(row) for row in g]
    idx = [(r, c) for r in range(len(g)) for c in range(len(g[0]))]
    rng.shuffle(idx)
    changed = 0
    for r, c in idx:
        alt = [v for v in present if v != out[r][c]]
        if not alt:
            continue
        out[r][c] = rng.choice(alt)
        changed += 1
        if changed >= n:
            break
    return out if changed else None


def make_distractors(gold: Grid, test_input: Grid, demo_outputs: List[Grid],
                     n: int, rng: random.Random, *, tight: bool = False,
                     palette: Optional[List[int]] = None) -> List[Tuple[Grid, str]]:
    """Up to `n` distinct wrong grids, drawn with generator-family diversity.

    Shape-preserving families come first so the options cannot be eliminated by size
    alone; each family contributes at most one option before we cycle back for
    seconds. Returns [(grid, kind)].
    """
    families: List[List[Tuple[str, Grid]]] = [
        # geometric (shape-preserving on the gold's own shape, or square-only)
        [(k, f(gold)) for k, f in (("flip_h", _flip_h), ("flip_v", _flip_v),
                                   ("rot180", _rot180))]
        + ([("transpose", _transpose(gold)), ("rot90", _rot90(gold))]
           if shape(gold)[0] == shape(gold)[1] else []),
        # colour
        [(k, v) for k, v in (("swap_colors", _swap_colors(gold, rng)),
                             ("recolor", _recolor(gold, rng,
                                                  palette if tight else None)))
         if v is not None],
        # local corruption (two independent draws)
        [(k, v) for k, v in (("corrupt", _corrupt(gold, rng, cap=4 if tight else None)),
                             ("corrupt2", _corrupt(gold, rng, 0.12,
                                                   cap=4 if tight else None)))
         if v is not None],
        # structural "plausible wrong rule": copy the input, or reuse a demo output
        [("copy_input", [list(r) for r in test_input])]
        + [("demo_output", [list(r) for r in d]) for d in demo_outputs
           if shape(d) == shape(gold)],
    ]
    for fam in families:
        rng.shuffle(fam)

    seen = {json.dumps(gold)}
    picked: List[Tuple[Grid, str]] = []
    # round-robin across families -> at most one per family before any repeats
    for rnd in range(max((len(f) for f in families), default=0)):
        for fam in families:
            if rnd >= len(fam) or len(picked) >= n:
                continue
            kind, g = fam[rnd]
            key = json.dumps(g)
            if key in seen:
                continue
            seen.add(key)
            picked.append((g, kind))
        if len(picked) >= n:
            break
    return picked[:n]


# ---------------------------------------------------------------------------
# prompt assembly
# ---------------------------------------------------------------------------

def build_question(demos: List[Tuple[Grid, Grid]], test_input: Grid,
                   options: Optional[List[Grid]] = None, *,
                   newline_rows: bool = False, legend: bool = False) -> str:
    gt = lambda g: grid_to_text(g, newline_rows)
    parts = [PROMPT_HEAD]
    if legend:
        parts.append(LEGEND)
    parts.append("")
    for i, (gi, go) in enumerate(demos, 1):
        parts.append(f"Example Input {i}: {gt(gi)}")
        parts.append(f"Example Output {i}: {gt(go)}")
    parts.append("")
    parts.append(f"New Input: {gt(test_input)}")
    parts.append("")
    if options is None:
        # ARC-VL free-form: generate the matrix itself
        parts.append("Put the output matrix within \\boxed{}.")
        return "\n".join(parts)
    parts.append("Which of the following is the correct output matrix for the New Input?")
    for L, g in zip(LETTERS, options):
        parts.append(f"{L}. {gt(g)}")
    parts.append("")
    letters = ", ".join(LETTERS[:len(options) - 1]) + f", or {LETTERS[len(options) - 1]}"
    parts.append(f"Answer with the letter ({letters}) of the correct output matrix.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="evaluation", choices=["training", "evaluation"])
    ap.add_argument("--data_dir", default=None,
                    help="local ARC-AGI checkout containing training/ and evaluation/ "
                         "(default: download the 452 KB repo tarball)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--format", default="mc", choices=["mc", "freeform"])
    ap.add_argument("--n_options", type=int, default=4)
    ap.add_argument("--variants", type=int, default=3,
                    help="option-order variants per task; gold sits in a different "
                         "position in each (consistency-across-variants scoring)")
    ap.add_argument("--tight_distractors", action="store_true",
                    help="harder distractors, per the data audit: recolours stay inside "
                         "the task's own palette (else the odd colour is a free "
                         "elimination) and corruptions are capped at 4 cells (else heavy "
                         "noise is rejectable at a glance)")
    ap.add_argument("--verify_variants", type=int, default=3,
                    help="extra HELD-OUT option orderings per task, disjoint from "
                         "--variants, used to re-test discovered programs and measure "
                         "the lucky-guess false-positive rate")
    ap.add_argument("--max_cells", type=int, default=200,
                    help="drop tasks where any single grid exceeds this many cells "
                         "(a 30x30 grid is ~1800 tokens on its own); 0 = no filter")
    ap.add_argument("--max_demos", type=int, default=0,
                    help="cap the number of demo pairs (0 = ARC-VL behaviour: all of them)")
    ap.add_argument("--newline_rows", action="store_true",
                    help="render one grid row per line instead of ARC-VL's bare str()")
    ap.add_argument("--legend", action="store_true", help="include ARC-VL's colour legend")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=0, help="pretty-print N built items to stderr")
    args = ap.parse_args(argv)

    prefix = "arc1t" if args.split == "training" else "arc1e"
    out_path = args.out or f"data/arc1-{'train' if args.split == 'training' else 'eval'}-mc.jsonl"

    tasks = fetch_tasks(args.split, args.data_dir)
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"[src] {len(tasks)} tasks in ARC-AGI-1/{args.split}", file=sys.stderr)

    n_big = n_nodist = 0
    recs = []
    kind_hist: Counter = Counter()
    gold_letters: Counter = Counter()
    same_shape_all = 0
    diff_fracs: List[float] = []
    qchars: List[int] = []

    for tid, task in tasks:
        demos = [(p["input"], p["output"]) for p in task["train"]]
        if args.max_demos:
            demos = demos[: args.max_demos]
        test_in = task["test"][0]["input"]
        gold = task["test"][0]["output"]

        grids = [g for pair in demos for g in pair] + [test_in, gold]
        if args.max_cells and max(cells(g) for g in grids) > args.max_cells:
            n_big += 1
            continue

        pid = f"{prefix}-{tid}"
        if args.format == "freeform":
            q = build_question(demos, test_in, None, newline_rows=args.newline_rows,
                               legend=args.legend)
            recs.append({"id": pid, "question": q,
                         "answer": grid_to_text(gold, args.newline_rows),
                         "task_id": tid, "n_demos": len(demos),
                         "gold_shape": list(shape(gold))})
            qchars.append(len(q))
            continue

        rng = random.Random(f"{args.seed}:{tid}")
        palette = sorted({v for g in grids for row in g for v in row})
        dis = make_distractors(gold, test_in, [d[1] for d in demos],
                               args.n_options - 1, rng,
                               tight=args.tight_distractors, palette=palette)
        if len(dis) < args.n_options - 1:
            n_nodist += 1
            continue
        for _, k in dis:
            kind_hist[k] += 1

        # option-order variants: gold in a different slot in each
        n_opt = args.n_options
        n_var = min(args.variants, n_opt)
        gold_slots = rng.sample(range(n_opt), n_var)
        variants = []
        used_orderings = set()

        def make_variant(slot: int, others: List[Grid]) -> Dict[str, str]:
            opts = others[:slot] + [gold] + others[slot:]
            used_orderings.add(json.dumps(opts))
            v = {"question": build_question(demos, test_in, opts,
                                           newline_rows=args.newline_rows,
                                           legend=args.legend),
                 "answer": LETTERS[slot]}
            qchars.append(len(v["question"]))
            return v

        for slot in gold_slots:
            others = [g for g, _ in dis]
            rng.shuffle(others)
            variants.append(make_variant(slot, others))
            gold_letters[LETTERS[slot]] += 1

        # Held-out orderings for the lucky-guess control: a program that "solves" a
        # problem in MCTS is re-scored on these, so a guess that happened to survive
        # k orderings has to survive k MORE it has never seen. Guaranteed disjoint
        # from `variants` as whole option sequences, and gold-slot-diverse.
        verify: List[Dict[str, str]] = []
        if args.verify_variants:
            slot_order = ([s for s in range(n_opt) if s not in gold_slots]
                          + list(gold_slots))
            tries = 0
            while len(verify) < args.verify_variants and tries < 200:
                tries += 1
                slot = slot_order[len(verify) % len(slot_order)]
                others = [g for g, _ in dis]
                rng.shuffle(others)
                if json.dumps(others[:slot] + [gold] + others[slot:]) in used_orderings:
                    continue
                verify.append(make_variant(slot, others))

        if all(shape(g) == shape(gold) for g, _ in dis):
            same_shape_all += 1
        for g, _ in dis:
            if shape(g) == shape(gold):
                n = cells(gold)
                d = sum(1 for r in range(len(gold)) for c in range(len(gold[0]))
                        if gold[r][c] != g[r][c])
                diff_fracs.append(d / n)

        recs.append({"id": pid, "question": variants[0]["question"],
                     "answer": variants[0]["answer"], "variants": variants,
                     "verify_variants": verify,
                     "task_id": tid, "n_demos": len(demos),
                     "gold_shape": list(shape(gold)),
                     "max_grid_cells": max(cells(g) for g in grids),
                     "distractor_kinds": [k for _, k in dis]})

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    print(f"[out] wrote {len(recs)} problems -> {out_path}", file=sys.stderr)
    print(f"[drop] {n_big} over --max_cells={args.max_cells}; "
          f"{n_nodist} could not yield {args.n_options - 1} distinct distractors",
          file=sys.stderr)
    if args.format == "mc":
        tot = sum(gold_letters.values())
        bal = {L: f"{gold_letters[L] / tot:.3f}" for L in LETTERS[: args.n_options]}
        print(f"[mc] variants/task={min(args.variants, args.n_options)}  "
              f"gold-letter balance={bal}", file=sys.stderr)
        print(f"[mc] all-options-same-shape: {same_shape_all}/{len(recs)} "
              f"({same_shape_all / max(1, len(recs)):.1%})", file=sys.stderr)
        print(f"[mc] gold-vs-distractor differing cells: median "
              f"{med(diff_fracs):.1%} of the grid", file=sys.stderr)
        print(f"[mc] distractor kinds: {dict(kind_hist.most_common())}", file=sys.stderr)
        print(f"[mc] guessing baselines: 1 variant {1/args.n_options:.3f}, "
              f"all-{min(args.variants,args.n_options)} "
              f"{(1/args.n_options)**min(args.variants,args.n_options):.4f}", file=sys.stderr)
    print(f"[len] question chars: median {med(qchars)}, max {max(qchars) if qchars else 0} "
          f"(~{med(qchars)//3} tokens median)", file=sys.stderr)

    for r in recs[: args.sample]:
        print("\n" + "=" * 78, file=sys.stderr)
        print(f"id={r['id']}  answer={r['answer']}", file=sys.stderr)
        print(r["question"], file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
