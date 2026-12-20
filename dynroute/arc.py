"""Textual ARC-AGI-1 (paper §4.2, Table 2, Appendix C): the bed, forced-choice scoring, the program pool,
per-task fitting and the 15-member vote, as they ran for DeepSeek-R1-Distill-Qwen-7B.

Bed (`bed`, `fit_items`; was prep_arc.py / prep_arc_fitdemos.py, defaults as run). Each ARC-AGI-1 task with
every grid <= 200 cells becomes a 4-way multiple choice: the test output plus three distractor grids derived
from it (geometric, colour, corruption, "plausible wrong rule" families, drawn round-robin). The question is
the ARC-VL text prompt with grids as Python lists. As it ran: no colour legend (the paper says there is one).
Each item stores 3 option orderings `variants` (gold in a different slot each) and 3 further orderings
`verify_variants` (disjoint, used as held-out orderings). 262/400 training and 177/400 evaluation tasks pass.
Fit items: each demonstration in turn is the query with the other demonstrations as context (at most 4 per
task), 8 orderings each (gold twice in every slot). `bed`/`fit_items` reproduce data/arc1-*.jsonl byte for
byte (checks/check_arc_bed.py).

Scoring (`forced_choice`, `score`; was arc_mc.py). Immediate prompt with the "r1" scaffold; ONE forward pass,
the answer is the arg-max over the four letter tokens at the answer position; P(gold) is the softmax over those
four logits (the ARC fitness term of Eq. 1). A task counts as correct only if the gold is picked under all k=3
orderings. As it ran, the plain pass stops at the first miss (`picks` then holds fewer than 3 letters), the
evidence pass (`full=True`) scores every ordering. `score_cot` is the CoT arm: greedy reasoning up to a token
budget, letter (or grid) from the last \\boxed{}, else budget forcing.

Pool (`search_task`, `discovered`, `motif_programs`, `pool`; was generate_mcts.py --task arc_mc,
analyze_arc_mcts.py --routes_out, make_arc_pool.py). MCTS on the 262 training tasks (150 programs per task,
reward = correct on all 3 orderings - .2 x executed length / 28); `discovered` = the 40 most frequent
programs the search called valid (raw search labels: NOT the held-out-verified ones, although Appendix C says
"verified"); `pool` = standard pass + 56 motif-designed programs + those 40 minus one duplicate = 96 routes
(95 programs). Reproduces routes_arc.json / pool_arc_oneshot.json exactly (checks/check_arc_search.py).

Fitting and voting on the evaluation split (`select`, `vote15`; was analyze_fitdemos.py and the Aug-20
/tmp/arcrepro/arc_ensemble.py, recovered verbatim from the session transcript). Evidence = P(gold) per
(fit item, ordering) cell for every pool program. Program = the program with the highest mean P(gold) over
all cells (identity excluded). Vote15 = the recipe in `vote15` (bagged halves of the cells, not the
"8-of-10 demonstration subsets" of the MMLU vote); as it ran it checks only the orderings that the first pool
program's truncated test record reached, which inflates it (see `vote15`).
Checks: checks/check_arc_bed.py, check_arc_search.py, check_arc_vote.py (CPU, local), check_arc_readout.py
(CPU, needs the model).
"""
import io
import json
import math
import os
import random
import re
import tarfile
import urllib.request
from collections import Counter

from .prompts import render

TARBALL = "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.tar.gz"
PROMPT_HEAD = ("I will provide you with several input and output matrices. You need to "
               "find the matrix-changing rule from it and apply it to the new input.")
LETTERS = "ABCDEFGH"
D = 28                        # DeepSeek-R1-Distill-Qwen-7B layers

# ---------------------------------------------------------------------------------------------------------
# bed construction (prep_arc.py, prep_arc_fitdemos.py)
# ---------------------------------------------------------------------------------------------------------


def fetch_tasks(split, src=None):
    """[(task id, task json)] of ARC-AGI-1 `split` ('training'/'evaluation'), sorted by id. `src`: a local
    checkout's data/ dir (env ARC_AGI_DIR); otherwise the public repository tarball (~300 KB) is read in memory."""
    src = src or os.environ.get("ARC_AGI_DIR")
    if src:
        d = os.path.join(src, split)
        # task id = file name without ".json"
        return [(n[:-5], json.load(open(os.path.join(d, n)))) for n in sorted(os.listdir(d)) if n.endswith(".json")]
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(TARBALL, timeout=120).read())) as tf:
        # members are ARC-AGI-master/data/<split>/<id>.json: parts 1-2 select the split, part 3 minus ".json" is the id
        out = [(m.name.split("/")[3][:-5], json.load(tf.extractfile(m))) for m in tf.getmembers()
               if m.isfile() and m.name.split("/")[1:3] == ["data", split]]
    return sorted(out)


cells = lambda g: len(g) * len(g[0]) if g and g[0] else 0          # number of cells of a grid (0 if empty)
shape = lambda g: [len(g), len(g[0]) if g and g[0] else 0]          # [rows, columns] of a grid


def _swap_colors(g):
    """Swap the two most frequent non-zero colours (any two if fewer). None if the grid has a single colour."""
    cnt = Counter(v for row in g for v in row)
    nz = [c for c, _ in cnt.most_common() if c != 0]                 # non-zero colours, most frequent first
    pool = nz if len(nz) >= 2 else [c for c, _ in cnt.most_common()]   # fewer than 2 non-zero: background 0 too
    if len(pool) < 2:
        return None
    a, b = pool[:2]
    return [[b if v == a else a if v == b else v for v in row] for row in g]


def _recolor(g, rng, palette=None):
    """Replace one present colour by an absent one (from the task's palette if given: the tight variant).
    None if no colour is absent (from the palette)."""
    present = sorted({v for row in g for v in row})
    src = [c for c in present if c != 0] or present                  # the colour replaced: non-zero unless only 0
    cand = [c for c in (palette or range(10)) if c not in present]   # its replacement: a colour not in the grid
    if not cand or not src:
        return None
    a, b = rng.choice(src), rng.choice(cand)
    return [[b if v == a else v for v in row] for row in g]


def _corrupt(g, rng, frac=.06, cap=None):
    """Change round(frac x cells) cells (at least 1, at most `cap`) to another colour present in the grid.
    None for a single-colour grid."""
    present = sorted({v for row in g for v in row})
    if len(present) < 2:
        return None
    n = max(1, round(frac * cells(g)))
    n = min(n, cap) if cap else n
    # copy of the grid, every (row, column) coordinate, number of cells changed so far
    out, idx, changed = [list(r) for r in g], [(r, c) for r in range(len(g)) for c in range(len(g[0]))], 0
    rng.shuffle(idx)                                                 # cells are changed in random order
    for r, c in idx:
        out[r][c] = rng.choice([v for v in present if v != out[r][c]])   # any other colour of the grid
        changed += 1
        if changed >= n:
            break
    return out


def distractors(gold, test_in, demo_outputs, rng, n=3, tight=False, palette=None):
    """[(grid, kind)]: up to n distinct wrong grids, one per family before any family gives a second.
    The random draws happen in this order: recolour, corrupt, corrupt2, then one shuffle per family.
    gold, test_in: grids (lists of rows); demo_outputs: the context demonstrations' output grids;
    tight / palette: the tight-distractor variant (recolour within `palette`, at most 4 corrupted cells)."""
    sq = len(gold) == len(gold[0])                   # transpose / rot90 keep the shape only on square grids
    # family 1, geometric: mirror left-right, mirror top-bottom, rotate 180 (+ transpose, rotate 90 if square)
    fams = [[("flip_h", [r[::-1] for r in gold]), ("flip_v", [list(r) for r in gold[::-1]]),
             ("rot180", [r[::-1] for r in gold[::-1]])]
            + ([("transpose", [list(r) for r in zip(*gold)]), ("rot90", [list(r) for r in zip(*gold[::-1])])] if sq else [])]
    colour = [("swap_colors", _swap_colors(gold)), ("recolor", _recolor(gold, rng, palette if tight else None))]
    corrupt = [("corrupt", _corrupt(gold, rng, cap=4 if tight else None)),      # 6% of the cells changed
               ("corrupt2", _corrupt(gold, rng, .12, cap=4 if tight else None))]   # 12%
    # families 2 (colour) and 3 (corruption) without the candidates that returned None; family 4, "plausible
    # wrong rule": the test input copied, or a context demonstration's output of the gold's shape
    fams += [[(k, v) for k, v in colour if v is not None], [(k, v) for k, v in corrupt if v is not None],
             [("copy_input", [list(r) for r in test_in])]
             + [("demo_output", [list(r) for r in d]) for d in demo_outputs if shape(d) == shape(gold)]]
    for f in fams:
        rng.shuffle(f)
    seen, picked = {json.dumps(gold)}, []           # a candidate equal to the gold or to an earlier pick is skipped
    for rnd in range(max(len(f) for f in fams)):    # round rnd takes the rnd-th candidate of every family in turn
        for f in fams:
            if rnd < len(f) and len(picked) < n and json.dumps(f[rnd][1]) not in seen:
                seen.add(json.dumps(f[rnd][1]))
                picked.append((f[rnd][1], f[rnd][0]))
        if len(picked) >= n:
            break
    return picked[:n]


def question(demos, test_in, options):
    """The ARC-VL text prompt with lettered options (grids as str() of the nested list).
    demos: [(input grid, output grid)] shown as examples; options: the candidate output grids, in slot order."""
    lines = [PROMPT_HEAD, ""]
    for i, (a, b) in enumerate(demos, 1):
        lines += [f"Example Input {i}: {a}", f"Example Output {i}: {b}"]
    lines += ["", f"New Input: {test_in}", "", "Which of the following is the correct output matrix for the New Input?"]
    lines += [f"{L}. {g}" for L, g in zip(LETTERS, options)]                       # "A. [[...]]" per option
    letters = ", ".join(LETTERS[:len(options) - 1]) + f", or {LETTERS[len(options) - 1]}"   # "A, B, C, or D"
    return "\n".join(lines + ["", f"Answer with the letter ({letters}) of the correct output matrix."])


def bed(split, tasks, max_cells=200, tight=False, seed=17, n_opt=4):
    """The 3-demonstration MC items (data/arc1-{train,eval}-mc[-t].jsonl).
    tasks: [(task id, task json)] as `fetch_tasks` returns them; tight=True: the tight-distractor bed (-t).
    Returns one record per kept task, in the order of `tasks`."""
    prefix, recs = "arc1t" if split == "training" else "arc1e", []
    for tid, task in tasks:
        demos = [(p["input"], p["output"]) for p in task["train"]]
        test_in, gold = task["test"][0]["input"], task["test"][0]["output"]       # only the first test pair is used
        grids = [g for pair in demos for g in pair] + [test_in, gold]             # every grid of the item
        if max(cells(g) for g in grids) > max_cells:                             # size filter (200 cells)
            continue
        rng = random.Random(f"{seed}:{tid}")         # per-task stream: independent of which other tasks are kept
        dis = distractors(gold, test_in, [d[1] for d in demos], rng, n_opt - 1, tight,
                          sorted({v for g in grids for row in g for v in row}))    # palette: colours of the item
        if len(dis) < n_opt - 1:                     # fewer than 3 distinct distractors: task dropped
            continue
        used = set()                                 # serialised option lists already given to an ordering

        def variant(slot):
            """One ordering: the distractors reshuffled, gold inserted at `slot`.
            Returns (options, {question, answer letter})."""
            others = [g for g, _ in dis]
            rng.shuffle(others)
            opts = others[:slot] + [gold] + others[slot:]
            return opts, {"question": question(demos, test_in, opts), "answer": LETTERS[slot]}

        slots, variants = rng.sample(range(n_opt), 3), []    # 3 distinct gold slots for the selection orderings
        for s in slots:
            opts, v = variant(s)
            used.add(json.dumps(opts))
            variants.append(v)
        # gold slots of the held-out orderings, cycled: the slot left out above first, then the selection slots
        order, verify, tries = [s for s in range(n_opt) if s not in slots] + slots, [], 0
        while len(verify) < 3 and tries < 200:       # held-out orderings: never one of the 3 above
            tries += 1
            opts, v = variant(order[len(verify) % len(order)])   # a rejected draw retries the same slot
            if json.dumps(opts) not in used:
                used.add(json.dumps(opts))
                verify.append(v)
        # top-level question / answer = the first selection ordering
        recs.append({"id": f"{prefix}-{tid}", "question": variants[0]["question"], "answer": variants[0]["answer"],
                     "variants": variants, "verify_variants": verify, "task_id": tid, "n_demos": len(demos),
                     "gold_shape": shape(gold), "max_grid_cells": max(cells(g) for g in grids),
                     "distractor_kinds": [k for _, k in dis]})
    return recs


def fit_items(tasks, keep, prefix="arc1e", n_var=8, max_demos=4, seed=17, n_opt=4):
    """Leave-one-demonstration-out fit items for the tasks in `keep` (data/arc1-fitdemos-eval.jsonl):
    demonstration i is the query, the others are the context; n_var orderings, gold in each slot n_var/4 times."""
    recs = []
    for tid, task in sorted(t for t in tasks if t[0] in keep):      # kept tasks (keep: task ids), in id order
        demos = [(p["input"], p["output"]) for p in task["train"]]
        grids = [g for pair in demos for g in pair] + [task["test"][0]["input"], task["test"][0]["output"]]
        palette = sorted({v for g in grids for row in g for v in row})   # unused below: tight is False
        # the first max_demos demonstrations become queries in turn; a task with one demonstration gives none
        for i, (q_in, gold) in enumerate(demos[:max_demos] if len(demos) >= 2 else []):
            # context = all other demonstrations (also those beyond max_demos); per-(task, demonstration) stream
            ctx, rng = demos[:i] + demos[i + 1:], random.Random(f"{seed}:{tid}:fit{i}")
            dis = distractors(gold, q_in, [d[1] for d in ctx], rng, n_opt - 1, False, palette)
            if len(dis) < n_opt - 1:                 # fewer than 3 distinct distractors: no item for this one
                continue
            # gold slots: 0..3 repeated ceil(n_var / 4) times, cut to n_var (8 -> each slot twice), shuffled
            slots = (list(range(n_opt)) * ((n_var + n_opt - 1) // n_opt))[:n_var]
            rng.shuffle(slots)
            used, variants = set(), []
            for slot in slots:
                for _ in range(200):                  # as it ran: after 200 tries a repeated ordering is kept
                    others = [g for g, _ in dis]
                    rng.shuffle(others)
                    opts = others[:slot] + [gold] + others[slot:]
                    if json.dumps(opts) not in used:
                        used.add(json.dumps(opts))
                        break
                variants.append({"question": question(ctx, q_in, opts), "answer": LETTERS[slot]})
            # top-level question / answer = the first ordering
            recs.append({"id": f"{prefix}-{tid}-fit{i}", "task_id": tid, "role": f"fit{i}",
                         "question": variants[0]["question"], "answer": variants[0]["answer"], "variants": variants,
                         "n_ctx_demos": len(ctx), "gold_shape": shape(gold), "distractor_kinds": [k for _, k in dis]})
    return recs


# ---------------------------------------------------------------------------------------------------------
# forced-choice and CoT scoring (arc_mc.py); model code, needs torch
# ---------------------------------------------------------------------------------------------------------

COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"   # budget forcing: close the thinking, open the answer


def letter_ids(tok, letters="ABCD"):
    """Token id of each option letter (the first token of its encoding, no special tokens)."""
    return [tok.encode(L, add_special_tokens=False)[0] for L in letters]


def forced_choice(model, tok, q, path, letters="ABCD"):
    """(chosen letter, probabilities over the letters) of one forward pass of `path`, no KV cache."""
    import torch
    from .programs import run_program
    with run_program(model, path), torch.no_grad():
        ids = tok(render(tok, q, "r1"), return_tensors="pt").input_ids.to(model.device)   # ends in "\boxed{"
        row = model(input_ids=ids, use_cache=False).logits[0, -1].float()       # next-token logits, (vocab,)
    vals = [float(row[i]) for i in letter_ids(tok, letters)]                     # the four letter logits
    z = [math.exp(v - max(vals)) for v in vals]                                  # softmax over the letters only
    return letters[vals.index(max(vals))], [x / sum(z) for x in z]               # tie -> the earlier letter


def score(model, tok, variants, path, full=False):
    """k-ordering consistency. full=False: stop at the first miss (as the plain passes ran);
    full=True: every ordering, with P(gold) per ordering (the evidence passes, --full_evidence).
    variants: the item's orderings [{question, answer letter}]. Returns {correct, picks, answer = "picks|golds",
    p_gold_all (full=True only)}."""
    picks, p_gold = [], []
    for v in variants:
        L, probs = forced_choice(model, tok, v["question"], path)
        picks.append(L)
        p_gold.append(probs["ABCD".index(v["answer"])])                  # P(gold) of this ordering
        if L != v["answer"] and not full:
            break
    golds = "".join(v["answer"] for v in variants[:len(picks)])     # as it ran: the record ends where picks end
    # correct = the gold letter under every ordering; a stopped (shorter) pick string never matches
    return {"correct": "".join(picks) == "".join(v["answer"] for v in variants), "picks": picks,
            "answer": "".join(picks) + "|" + golds,
            **({"p_gold_all": [round(p, 6) for p in p_gold]} if full else {})}


def _cot_letter(resp, q):
    """Letter of the last \\boxed{}: a bare letter, or a grid matched to the options; else a trailing letter.
    resp: the generated text; q: the question (for its option grids). "" if no letter is found."""
    spans, i = [], resp.find("\\boxed{")
    while i >= 0:                                    # contents of every \boxed{...}, braces matched
        k, depth = i + 7, 1                          # 7 = len("\\boxed{"); k scans to the matching "}"
        while k < len(resp) and depth:
            depth += {"{": 1, "}": -1}.get(resp[k], 0)
            k += 1
        spans.append(resp[i + 7:k - 1])              # without the closing brace (unclosed: to the end, last char cut)
        i = resp.find("\\boxed{", k)
    # option letter -> its grid without whitespace, from the question's "A. [[...]]" lines
    opts = {L: re.sub(r"\s", "", g) for L, g in re.findall(r"^([A-H])\.\s*(\[\[.*\]\])\s*$", q, re.M)}
    for s in reversed(spans):                        # the last box that gives a letter wins
        t = s.strip().strip("()").strip()            # "(B)" / " B " -> "B"
        if len(t) == 1 and t.upper() in LETTERS:
            return t.upper()
        # a boxed grid: the option whose grid equals it up to whitespace
        hit = [L for L, g in opts.items() if t.startswith("[[") and g == re.sub(r"\s", "", t)]
        if hit:
            return hit[0]
    m = re.findall(r"\b([A-H])\b[.)]?\s*$", resp.strip())   # else a lone letter ending the text ("... B." / "B)")
    return m[-1].upper() if m else ""


def score_cot(model, tok, variants, path, budget):
    """CoT arm (--arc_cot): greedy reasoning up to `budget` tokens per ordering; if no letter was committed,
    append COT_FORCE to the generated tokens and take the forced choice (budget forcing).
    Every ordering is scored (no stop at the first miss). Returns {correct, picks, n_forced}."""
    import torch
    from .programs import run_program
    picks, forced = [], 0
    ids_l = letter_ids(tok)
    with run_program(model, path), torch.no_grad():
        for v in variants:
            ids = tok(render(tok, v["question"], "r1", mode="cot"), return_tensors="pt").input_ids.to(model.device)
            # greedy; KV cache only for the standard pass (other programs run cache-free, see programs.py)
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                                 do_sample=False, pad_token_id=tok.pad_token_id, use_cache=path == list(range(D)))
            # out: (1, prompt + generated tokens); only the generated part is parsed
            L = _cot_letter(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), v["question"])
            if not L:                                # no letter committed: force the answer after the chain
                f = torch.cat([out, tok(COT_FORCE, return_tensors="pt", add_special_tokens=False).input_ids.to(out.device)], 1)
                row = model(input_ids=f, use_cache=False).logits[0, -1].float()
                # arg-max over the four letter logits (tie -> the earlier letter); count the forced orderings
                L, forced = "ABCD"[max(range(4), key=lambda j: float(row[ids_l[j]]))], forced + 1
            picks.append(L)
    golds = "".join(v["answer"] for v in variants)
    return {"correct": "".join(picks) == golds, "picks": picks, "n_forced": forced}


# ---------------------------------------------------------------------------------------------------------
# program pool (generate_mcts.py --task arc_mc, analyze_arc_mcts.py --routes_out, make_arc_pool.py)
# ---------------------------------------------------------------------------------------------------------


def search_task(model, tok, item, index):
    """The training-split search for one task (job 7157): 150 programs, reward = correct on all 3 orderings
    - .2 x len/28, standard pass first, seed 42 + the task's line index in arc1-train-mc.jsonl.
    As it ran: p_skip .12, p_loop .08, blocks <= 4 layers repeated <= 2 extra times, explore_eps .1
    (the MMLU searches used p_loop .15, eps .2). Returns the evaluated programs in order.
    Each is a search.MCTS record {path, len, n_distinct, n_repeat, reward, correct}."""
    from .search import MCTS

    def reward(path):
        """MCTS reward of a program: 1 if correct on all 3 selection orderings, minus .2 x executed length / 28.
        Returns (reward, {correct})."""
        ok = score(model, tok, item["variants"], path)["correct"]
        return (1.0 if ok else 0.0) - .2 * (len(path) / D), {"correct": ok}
    # max_k keeps its default 4 (blocks <= 4 layers); max_r=2: at most 2 extra passes
    m = MCTS(D, reward, rollouts=150, p_skip=.12, p_loop=.08, max_r=2, explore_eps=.1, seed=random.Random(42 + index))
    m.run()
    return m.evaluated


def kind(path):
    """'loop' (repeats only), 'skip' (skips only), 'mix' (both) or 'full' (the standard pass), for D = 28."""
    rep, skip = len(path) - len(set(path)), D - len(set(path))      # extra executions; layers never executed
    return "mix" if rep and skip else "loop" if rep else "skip" if skip else "full"


def discovered(searches, n=40):
    """routes_arc.json: the n programs most often labelled valid (correct on the 3 search orderings), counted
    over tasks in search order; ties keep first-seen order.
    searches: per task, the evaluated [(path, correct)] in evaluation order. Returns route records
    {id, type, path, n_problems}, the standard pass ("full") first."""
    cnt = Counter()
    for evaluated in searches:
        for path, correct in evaluated:
            if correct and path != list(range(D)):              # the standard pass is not counted
                cnt[tuple(path)] += 1                           # one count per task (paths are unique per search)
    # most_common: by count, equal counts in insertion (= first-seen) order
    return [{"id": "full", "type": "full", "path": list(range(D))}] + [
        {"id": f"A{i:03d}", "type": kind(p), "path": list(p), "n_problems": c} for i, (p, c) in enumerate(cnt.most_common(n))]


def _cycle(start, size, passes, path=None):
    """Run layers start..start+size-1 `passes` times (inserted into `path`, default the standard pass)."""
    path = path or list(range(D))
    # position of `start` in the path; the block, clipped at the last layer
    at, blk = path.index(start), list(range(start, min(start + size, D)))
    return path[:at] + blk * passes + path[at + len(blk):]      # the block's single run replaced by `passes` runs


def motif_programs():
    """The 56 programs designed from the loop-motif analysis of the verified repairs (in pool order):
    two-pass cycles in the early (0-3) and mid (13-17) bands, three-pass cycles at the strongest spots,
    an early plus a mid cycle, a mid cycle with late skips, and pure late skips as a no-cycle control."""
    # 36: two passes over blocks of 1-4 layers starting at layers 0-3 and 13-17
    progs = [_cycle(s, k, 2) for s in (0, 1, 2, 3, 13, 14, 15, 16, 17) for k in (1, 2, 3, 4)]
    # 6: three passes over blocks of 2-3 layers starting at 1, 15, 16
    progs += [_cycle(s, k, 3) for s in (1, 15, 16) for k in (2, 3)]
    # 6: two passes over 0-2 or 1-2, plus two passes over 14-17, 15-17 or 16-17
    progs += [_cycle(s2, k2, 2, _cycle(s1, k1, 2)) for s1, k1 in ((0, 3), (1, 2)) for s2, k2 in ((14, 4), (15, 3), (16, 2))]
    # 4: two passes over 15-17 with late layers skipped
    progs += [[l for l in _cycle(15, 3, 2) if l not in drop] for drop in ([21, 22, 23], [19, 20], [24, 25], [20, 23, 25])]
    # 4: no cycle, the standard pass with layers skipped (late ones, and 11-12)
    progs += [[l for l in range(D) if l not in drop] for drop in ([21, 22, 23], [19, 20, 21, 22], [24, 25], [11, 12])]
    return progs


def pool(found):
    """pool_arc_oneshot.json: standard pass, motif programs M000.., then the discovered ones A000.. (renumbered),
    dropping any program already in the pool. found: `discovered` output. Returns [{id, type, path}]."""
    out, seen = [], set()
    for rid, typ, path in ([("full", "full", list(range(D)))]
                           + [(f"M{i:03d}", kind(p), p) for i, p in enumerate(motif_programs())]
                           + [("A", r["type"], r["path"]) for r in found if r["id"] != "full"]):   # "A": numbered below
        if tuple(path) not in seen:                             # a duplicate keeps its first (earlier) entry
            seen.add(tuple(path))
            # discovered programs are renumbered A000, A001, ... by the number of A entries kept so far
            out.append({"id": rid if rid != "A" else f"A{sum(p['id'][0] == 'A' for p in out):03d}", "type": typ, "path": path})
    return out


def verify_sample(searches, seed=7, shards=4, n_disc=3, n_null=2):
    """Which programs the held-out-ordering control re-scored (verify_arc_programs.py, 4 shards):
    per task up to 3 search-valid programs and 2 search-invalid ones (the null), each list shuffled by a
    per-shard Random(7). As it ran this is a sample (333 of 657 valid programs), not "every" program.
    searches: [(task id, [(path, correct)] in evaluation order)] in task order.
    Returns [(task id, "discovered" | "null", path)], shard by shard."""
    todo = []
    for s in range(shards):
        rng = random.Random(seed)                   # every shard process started its own Random(7)
        for pid, evaluated in searches[s::shards]:  # shard s took every 4th task, starting at task s
            disc = [p for p, c in evaluated if c and p != list(range(D))]       # search-valid, standard pass excluded
            inval = [p for p, c in evaluated if not c and p != list(range(D))]  # search-invalid
            rng.shuffle(disc)
            rng.shuffle(inval)
            todo += [(pid, "discovered", p) for p in disc[:n_disc]] + [(pid, "null", p) for p in inval[:n_null]]
    return todo


# ---------------------------------------------------------------------------------------------------------
# per-task fitting and the 15-member vote (analyze_fitdemos.py, original arc_ensemble.py)
# ---------------------------------------------------------------------------------------------------------


def evidence(rows, task_of=lambda q: q.split("-")[1]):
    """{(task, route): {(fit item id, ordering): P(gold)}} from evidence-pass rows.
    rows: {id, route_id, p_gold_all}; task_of: item id -> task id (default: "arc1e-<task>-fit<i>" -> "<task>")."""
    ev = {}
    for r in rows:
        for o, p in enumerate(r.get("p_gold_all") or []):     # ordering index o; rows without P(gold) add nothing
            ev.setdefault((task_of(r["id"]), str(r["route_id"])), {})[(r["id"], o)] = float(p)
    return ev


def select(cells, routes, n_items=None, n_ord=8):
    """Program (Eq. 1 on the task's own demonstrations): arg-max over `routes` of the mean P(gold) over the
    task's cells, using the first n_items fit items (sorted ids) and their first n_ord orderings; ties -> the
    first route in sorted order. cells: {route: {(item, ordering): P(gold)}}.
    routes: the candidate route ids (callers leave out "full" to exclude the standard pass)."""
    # the task's fit item ids, read from the standard pass's cells (else the first route's); n_items=None: all
    items = sorted({i for i, _ in cells.get("full", cells[routes[0]])})[:n_items]
    best, best_s = None, -1.0
    for r in sorted(routes):
        v = [p for (i, o), p in sorted(cells[r].items()) if i in items and o < n_ord]   # P(gold) of the used cells
        if sum(v) / len(v) > best_s:                 # strictly greater: a later route never wins a tie
            best, best_s = r, sum(v) / len(v)
    return best


def vote15(task, cells, answers):
    """Vote15 exactly as the paper's .540 was computed (Aug-20 arc_ensemble.py). Units = the task's
    (fit item, ordering) cells. 15 configurations: seeded random halves of the cells and their complements
    (7 pairs + 1 half, skipping repeats). Member = arg-max program (identity excluded) of mean P(gold) on its
    half, weighted by that program's mean P(gold) on the complement; members choosing the same program are
    merged keeping the larger weight; weights floored at .01. Each ordering: weighted plurality of the members'
    recorded test picks; correct iff it equals the gold on every ordering checked.
    cells: {route: {cell: P(gold)}}; answers: {route: recorded test answer "picks|golds"}.
    As it ran, two artefacts of the short-circuiting test pass enter (both reproduced here on purpose):
      - a member that missed ordering o has no picks for later orderings and does not vote on them;
      - the golds are read from the record of the first program in sorted order (A000), which is truncated
        at A000's first miss, so only the orderings A000 reached are checked (1 of 3 when A000 misses the
        first). On data with complete records this inflates the vote: 60 training tasks (tf5) .400 -> .517."""
    rids = sorted(r for r in cells if r != "full")             # candidate programs, standard pass excluded
    picks = {r: a.split("|")[0] for r, a in answers.items()}   # recorded test letters per route, e.g. "AB"
    golds = answers[rids[0]].split("|")[1]                     # gold letters from the first program's record
    items = sorted(cells[rids[0]])                             # the task's (fit item, ordering) cells
    rng, half = random.Random(f"arcbag:{task}"), len(items) // 2
    subs, seen = [], set()
    while len(subs) < 15:
        h = tuple(sorted(rng.sample(items, half)))
        # a half and its complement while at most 13 subsets exist, then single halves; repeats skipped
        for cand in ((h, tuple(sorted(set(items) - set(h)))) if len(subs) <= 13 else (h,)):
            if cand not in seen and len(subs) < 15:
                seen.add(cand)
                subs.append(list(cand))
    members = {}                                               # chosen program -> its weight
    for sub in subs:
        # arg-max of mean P(gold) on the subset; ties -> first in sorted order
        m = max(rids, key=lambda r: sum(cells[r][i] for i in sub) / len(sub))
        oob = [i for i in items if i not in set(sub)]          # the cells the member was not fitted on
        members[m] = max(members.get(m, 0), sum(cells[m][i] for i in oob) / len(oob))
    for o, g in enumerate(golds):                              # only the orderings the gold record reached
        tally = Counter()
        for m, w in members.items():
            if o < len(picks[m]):                              # members whose record stopped earlier do not vote
                tally[picks[m][o]] += max(w, .01)
        # no vote, or the weighted plurality (tie -> the letter tallied first) is wrong: the task is missed
        if not tally or max(tally, key=tally.get) != g:
            return False
    return True


def lex_guess(item, key="variants"):
    """The strongest content-based guessing rule: always pick the lexicographically smallest option string.
    True iff that rule picks the gold under every ordering in item[key] (k=3 consistency)."""
    for v in item[key]:
        opts = dict(re.findall(r"^([A-D])\. (\[\[.*\]\])$", v["question"], re.M))   # letter -> grid string
        if min(opts, key=opts.get) != v["answer"]:             # letter of the smallest grid string
            return False
    return True
