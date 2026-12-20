"""The stored outputs every table is computed from ("the bank", dynroute/bank/).

An *arm* is one run of a fixed procedure (standard pass, a program, a CoT chain, a baseline router, ...) over
a set of queries: `<name>.jsonl.gz`, one row per query with
    id         "<subject>-test<n>-ord0" (test query) or "<subject>-fit<i>-ord0" (demonstration posed as query)
    answer     the normalised answer text the model produced;  gt: the gold option text
    correct    whitespace-insensitive exact match recorded at run time
    ans_conf   confidence in the answer (Eq. 2);  p_gold: fitness term of Eq. 1 (evidence arms)
A *search* is `<name>.json.gz`: {subject: {"full_reward": R(standard pass), "top": the 10 best programs with
path, reward R (Eq. 1) and p_gold_items (its 10 per-demonstration terms)}}.

Names are the original output-directory names; SOURCES.json maps each to the directory it was copied from
(see bank_export.py). DYNROUTE_BANK overrides the location.
"""
import gzip
import json
import os
from statistics import mean

BANK = os.environ.get("DYNROUTE_BANK", os.path.join(os.path.dirname(__file__), "bank"))


def rows(name):
    """All rows of a stored arm (list of dicts), or [] if it is not in the bank."""
    path = f"{BANK}/{name}.jsonl.gz"
    return [json.loads(line) for line in gzip.open(path, "rt")] if os.path.exists(path) else []


def arm(name, keep=None):
    """{query id: row}; `keep` filters rows (e.g. the PoLar predictor's rank-1 candidate)."""
    return {r["id"]: r for r in rows(name) if keep is None or keep(r)}


def searches(name):
    """A stored search: {subject: {"full_reward", "top"}}, or {} if it is not in the bank."""
    path = f"{BANK}/{name}.json.gz"
    return json.load(gzip.open(path, "rt")) if os.path.exists(path) else {}


def exists(name):
    """Whether the bank holds an arm or a search of this name."""
    return os.path.exists(f"{BANK}/{name}.jsonl.gz") or os.path.exists(f"{BANK}/{name}.json.gz")


def held_pair_weights(pattern, pairs):
    """Bagging weights: w[subject][m] = mean gold probability of member m's program on its two held-out
    demonstrations, read from the evidence arm `pattern.format(m=m)` (rows = the 10 demonstrations)."""
    w = {}
    for m, pair in enumerate(pairs):
        per = {}
        for q, r in arm(pattern.format(m=m)).items():
            s, i = q.split("-fit")[0], int(q.split("-fit")[1].split("-")[0])   # "<subject>-fit<i>-ord0" -> subject, i
            if i in pair:                                       # only the member's two held-out demonstrations
                per.setdefault(s, []).append(r["p_gold"])
        for s, v in per.items():
            w.setdefault(s, {})[m] = mean(v)
    return w
