"""Running the MMLU experiments (§3.2-3.3, §4.1, §4.3, Appendix B): everything Tables 1, 5, 6, 8 and 9 are
computed from. The tables themselves only read the stored outputs (dynroute/bank); this module regenerates them.

The bed (bank/mmlu_fit.jsonl.gz, bank/mmlu_test.jsonl.gz): 49 subjects; per subject 10 demonstrations and
20 test questions. A test item's `question` holds the 10 demonstrations as Q/A blocks followed by the test question
and its "choice:" lines; a fit item holds 9 demonstrations followed by the 10th as the query (Eq. 1's D_-i, x_i).
Golds are option texts.

Steps (each writes one directory under DYNROUTE_RUNS, named like the stored ones):
  search       per subject: MCTS over programs, reward = mean fitness over the subject's 10 fit items -> top-10
               (<key>_mcts/<subject>.json; bagging member m: 8 fit items, held-out pair PAIRS[m], seed 13+m)
  arm          one answer per test query: direct (standard pass), cot (standard pass, 10k-token chain),
               cand:k (the subject's k-th best program; cand:0 = "Program"), bag:m (member m's best program)
  evidence     fitness (Eq. 1) of a program on the 10 fit items: ident (standard pass), cand:k, bag:m
               (the bagging weights are member m's evidence on its held-out pair)

    python -m dynroute.mmlu lm8 search
    python -m dynroute.mmlu lm8 arm cand:0 --shard 0/7
As run: the DeepSeek and Qwen3 searches salted the seed per process (irreproducible); every later search used
the deterministic seed 13 + crc32(subject) % 100000 (search.task_seed), and re-running it reproduces the stored
top-10 exactly (checks/check_readout_gpu.py). Sampling was not seeded, so arms reproduce only in distribution.
"""
import argparse
import json
import os

from . import bank, models, prompts, readout
from .programs import identity
from .search import MCTS, task_seed
from .selection import exact_match

RUNS = os.environ.get("DYNROUTE_RUNS", "runs")
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 2), (1, 4), (3, 6), (5, 8), (7, 9),
         (0, 3), (1, 5), (2, 7), (4, 9), (6, 8)]


def items(split, subject=None):
    """Rows of the bed: split "fit" (demonstrations posed as queries) or "test"; optionally one subject only."""
    return [r for r in bank.rows(f"mmlu_{split}") if subject in (None, r["pid"])]


def immediate_prompt(tok, cfg, question):
    """The immediate-mode prompt (ends in the answer scaffold) with the model's scaffold and system prompt."""
    return prompts.render(tok, question, cfg["scaffold"], "immediate", cfg.get("system"))


def search(model, tok, cfg, subject, member=None, rollouts=300):
    """Top-10 programs of one subject (or of bagging member `member`, fitted on 8 of the 10 demonstrations)."""
    fit = items("fit", subject)
    if member is not None:
        # drop the member's held-out pair; the demonstration index i is read from the id "<subject>-fit<i>-ord0"
        fit = [it for it in fit if int(it["id"].split("-fit")[1].split("-")[0]) not in PAIRS[member]]
    P = [immediate_prompt(tok, cfg, it["question"]) for it in fit]   # rendered once, reused for every program

    def reward(path):                                 # Eq. 1: mean over the demonstrations of p(gold | rest, query)
        """Search reward of a program and its per-demonstration terms (stored with the program)."""
        p = [readout.fitness(model, tok, q, it["answer"], path)[0] for q, it in zip(P, fit)]
        return sum(p) / len(p), {"p_gold_items": [round(x, 4) for x in p]}

    # seed 13 for the full search and 13 + m for bagging member m (member 0 shares seed 13), salted by the subject
    m = MCTS(cfg["layers"], reward, rollouts, seed=task_seed(subject, 13 + (member or 0)))
    ranked = m.run()
    full = next(r["reward"] for r in m.evaluated if r["path"] == identity(cfg["layers"]))   # reward of the standard pass
    return {"task": subject, "n_evals": len(ranked), "top": ranked[:10], "full_reward": full}


def program_of(key, which, subject, layers):
    """The program an arm runs on a subject: 'ident', 'cand:k' (k-th of the search) or 'bag:m' (member's best)."""
    if which in ("ident", "direct", "cot"):
        return identity(layers)
    kind, k = which.split(":")
    name = f"{key}_mcts" if kind == "cand" else f"bag_{key}_m{k}"   # the full search, or member k's search
    # cand:k -> the k-th best program of the full search; bag:m -> the best program of member m's search
    return json.load(open(f"{RUNS}/{name}/{subject}.json"))["top"][0 if kind == "bag" else int(k)]["path"]


def answer_row(model, tok, cfg, it, path, mode):
    """One arm row of test item `it` under program `path`: mode "immediate" (Direct / Program) or "cot"."""
    if mode == "cot":
        # the CoT arm may use its own system prompt (Ministral-3: none) and sampling (Qwen3/3.5 thinking-mode card)
        prompt = prompts.render(tok, it["question"], cfg["scaffold"], "cot", cfg.get("cot_system", cfg.get("system")))
        ans, c, n_tok, forced = readout.answer_cot(model, tok, prompt, cfg["scaffold"], path,
                                                   cfg.get("cot_sampling", cfg["sampling"]))
        extra = {"resp_tokens": n_tok, "n_forced": int(forced)}
    else:
        ans, c = readout.answer(model, tok, immediate_prompt(tok, cfg, it["question"]), path, cfg["sampling"])
        extra = {}
    return {"id": it["id"], "answer": ans, "gt": it["answer"], "correct": exact_match(ans, it["answer"]),
            "ans_conf": c, "program": path, **extra}


def evidence_row(model, tok, cfg, it, path):
    """Fitness (Eq. 1) of program `path` on fit item `it`, with whether greedy decoding would emit the gold."""
    p, greedy = readout.fitness(model, tok, immediate_prompt(tok, cfg, it["question"]), it["answer"], path)
    return {"id": it["id"], "p_gold": p, "greedy_match": greedy, "program": path}


def out_name(key, step, which):
    """Output directory, named like the stored outputs."""
    kind, _, k = (which or "").partition(":")                 # "cand:3" -> ("cand", "3"); "direct" -> ("direct", "")
    if step == "search":
        return f"{key}_mcts" if which is None else f"bag_{key}_m{which}"
    if kind == "bag":
        return f"{'bagarm' if step == 'arm' else 'oobev'}_{key}_m{k}"
    if kind == "cand":
        return f"{key}_{'cand' if step == 'arm' else 'ev'}_k{k}"
    return f"{key}_" + {"direct": "direct", "cot": "cot", "ident": "idev"}[which]


def main():
    """Command line: python -m dynroute.mmlu <model key> <search|arm|evidence> [which] [--shard i/n]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("key", help="model key (models.MODELS) or ladder rung (models.LADDERS)")
    ap.add_argument("step", choices=["search", "arm", "evidence"])
    ap.add_argument("which", nargs="?", help="search: bagging member m | arm: direct, cot, cand:k, bag:m | evidence: ident, cand:k, bag:m")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    cfg, (i, n) = models.config(a.key), map(int, a.shard.split("/"))   # this process handles every n-th item from i
    model, tok = models.load(cfg["hf"])
    out = f"{RUNS}/{out_name(a.key, a.step, a.which)}"
    os.makedirs(out, exist_ok=True)
    subjects = sorted({r["pid"] for r in items("test")})      # pid = subject
    if a.step == "search":
        for s in subjects[i::n]:
            if not os.path.exists(f"{out}/{s}.json"):         # resume: skip finished subjects
                rec = search(model, tok, cfg, s, None if a.which is None else int(a.which))
                json.dump(rec, open(f"{out}/{s}.json", "w"))
        return
    split = "test" if a.step == "arm" else "fit"              # arms answer test queries; evidence scores fit items
    done = {json.loads(l)["id"] for f in os.listdir(out) for l in open(f"{out}/{f}")}   # resume
    with open(f"{out}/results.shard{i}.jsonl", "a") as sink:
        for it in items(split)[i::n]:
            if it["id"] in done:
                continue
            path = program_of(a.key, a.which, it["pid"], cfg["layers"])   # the program of this item's subject
            row = (answer_row(model, tok, cfg, it, path, "cot" if a.which == "cot" else "immediate") if a.step == "arm"
                   else evidence_row(model, tok, cfg, it, path))
            sink.write(json.dumps(row) + "\n")
            sink.flush()                                       # one row at a time, so a crash loses nothing


if __name__ == "__main__":
    main()
