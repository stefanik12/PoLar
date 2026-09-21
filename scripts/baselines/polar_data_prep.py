#!/usr/bin/env python3
"""Rebuild the PoLar-paper DART-Math question files (DM-1..5) from
``hkust-nlp/dart-math-pool-math``.

The paper trains one PolarPredictor per model on five DART-Math difficulty
buckets with 565/1349/1579/1537/1577 questions (DM-1..5, ~6.6k total).
Provenance check (HF datasets-server statistics, 2026-09):

  * ``dart-math-pool-math-query-info`` has 7500 queries with ``level`` in 1..5
    distributed 565/1349/1592/1690/2304;
  * the response pool itself contains ONLY correct responses
    (``ans_correct`` is True on all 1,615,233 rows),

so "unique queries that appear in the pool" (= queries with >=1 correct
response) reproduces the paper's per-level counts up to a handful of items:
levels 1 and 2 match exactly, levels 3-5 lose the queries no sampler ever
solved. This script therefore:

  1. streams the pool and keeps the FIRST occurrence of every query,
  2. dedups by normalized question text (whitespace-collapsed; NOT lowercased,
     LaTeX is case-sensitive),
  3. bins by the ``query_metadata['level']`` difficulty annotation into DM-1..5,
  4. deterministically shuffles each bin (seeded) and optionally trims to the
     paper counts / a per-diff cap,
  5. writes ``{data_root}/{model}/dart-math-diff-N/problems.jsonl`` for every
     roster model -- the problem lists that ``generate_mcts.py --problems``
     consumes (fields ``id``/``question``/``answer`` per
     ``generate_mcts.problem_fields``); MCTS then writes its
     ``merged_mcts_samples*.json`` into the same directories, which is the
     layout ``run_polar.py`` expects.

Dry-run without the ``datasets`` library / a full download:
  python scripts/baselines/polar_data_prep.py --rows_api_limit 300 --no_emit
fetches the first N pool rows through the HF datasets-server REST API (plain
``requests``) and reports the binning on that sample.

Full run (compute host with bandwidth; streams ~5 GB of parquet once):
  python scripts/baselines/polar_data_prep.py --data_root ./data
"""
import argparse
import ast
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional

POOL_DATASET = "hkust-nlp/dart-math-pool-math"
PAPER_COUNTS = {1: 565, 2: 1349, 3: 1579, 4: 1537, 5: 1577}

# Baseline roster (docs/baselines/README.md, PoLar section). One question-file
# set per model: the questions are identical, but generate_mcts.py keys its
# output directories by model_path, so each model gets its own copy.
DEFAULT_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "mistralai/Ministral-3-8B-Reasoning-2512",
    "Qwen/Qwen3.5-9B",
    "google/gemma-4-26B-A4B-it",
    "google/gemma-4-31B-it",
    "allenai/Olmo-3-7B-Instruct",
    "swiss-ai/Apertus-8B-Instruct-2509",
    "HuggingFaceTB/SmolLM3-3B",
]


def norm_q(s: str) -> str:
    """Dedup key: whitespace-collapsed question text (case-preserving)."""
    return " ".join(str(s or "").split())


def parse_level(meta: Any) -> Optional[int]:
    """query_metadata is a dict via `datasets` but its str() repr via the rows API."""
    if isinstance(meta, str):
        try:
            meta = ast.literal_eval(meta)
        except (ValueError, SyntaxError):
            return None
    if isinstance(meta, dict):
        try:
            lvl = int(meta.get("level"))
        except (TypeError, ValueError):
            return None
        return lvl if 1 <= lvl <= 5 else None
    return None


def iter_pool_rows_datasets(limit: Optional[int]):
    from datasets import load_dataset

    ds = load_dataset(POOL_DATASET, split="train", streaming=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            return
        yield row


def iter_pool_rows_api(limit: int):
    """First-N rows via the HF datasets-server REST API (dry-run path)."""
    import requests

    page = 100  # server-side max
    fetched = 0
    while fetched < limit:
        n = min(page, limit - fetched)
        r = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": POOL_DATASET, "config": "default", "split": "train",
                    "offset": fetched, "length": n},
            timeout=60,
        )
        r.raise_for_status()
        rows = r.json().get("rows", [])
        if not rows:
            return
        for item in rows:
            yield item["row"]
        fetched += len(rows)


def collect_questions(rows) -> Dict[int, List[Dict[str, Any]]]:
    """First occurrence per normalized question text, binned by level."""
    seen: Dict[str, int] = {}
    bins: Dict[int, List[Dict[str, Any]]] = {d: [] for d in range(1, 6)}
    n_rows = n_dupe = n_nolevel = 0
    for row in rows:
        n_rows += 1
        q = row.get("query") or ""
        key = norm_q(q)
        if not key:
            continue
        if key in seen:
            n_dupe += 1
            continue
        seen[key] = 1
        lvl = parse_level(row.get("query_metadata"))
        if lvl is None:
            n_nolevel += 1
            continue
        bins[lvl].append({
            "id": str(row.get("query_id") or f"q{len(seen)}"),
            "question": q,
            "answer": str(row.get("gt_ans") or ""),
            "level": lvl,
        })
        if n_rows % 200000 == 0:
            print(f"  ... {n_rows} pool rows, {len(seen)} unique questions", flush=True)
    print(f"[collect] {n_rows} pool rows -> {len(seen)} unique question texts "
          f"({n_dupe} duplicate-text rows skipped, {n_nolevel} without a level annotation)")
    return bins


def trim_bins(bins, target_counts, max_per_diff, seed):
    """Deterministic per-bin shuffle, then trim to min(target, cap)."""
    out = {}
    for d in range(1, 6):
        items = sorted(bins[d], key=lambda r: r["id"])
        random.Random(seed + d).shuffle(items)
        cap = target_counts.get(d) if target_counts else None
        if max_per_diff is not None:
            cap = max_per_diff if cap is None else min(cap, max_per_diff)
        if cap is not None and len(items) > cap:
            items = items[:cap]
        out[d] = items
    return out


def report(bins, trimmed):
    print(f"\n{'diff':>4} {'binned':>7} {'kept':>7} {'paper':>7} {'delta_vs_paper':>15}")
    for d in range(1, 6):
        kept = len(trimmed[d])
        print(f"{d:>4} {len(bins[d]):>7} {kept:>7} {PAPER_COUNTS[d]:>7} {kept - PAPER_COUNTS[d]:>+15}")
    tot_b, tot_k, tot_p = (sum(len(bins[d]) for d in bins),
                           sum(len(trimmed[d]) for d in trimmed), sum(PAPER_COUNTS.values()))
    print(f"{'all':>4} {tot_b:>7} {tot_k:>7} {tot_p:>7} {tot_k - tot_p:>+15}\n")


def emit(trimmed, data_root, models):
    for m in models:
        for d in range(1, 6):
            out_dir = os.path.join(os.path.abspath(os.path.expanduser(data_root)),
                                   m.strip("/"), f"dart-math-diff-{d}")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "problems.jsonl")
            with open(out_path, "w") as f:
                for row in trimmed[d]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[emit] {len(trimmed[d]):>5} questions -> {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="./data",
                    help="Root of the {data_root}/{model}/dart-math-diff-N/ layout.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="Model paths to emit question files for.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only stream the first N pool rows (datasets path).")
    ap.add_argument("--rows_api_limit", type=int, default=None,
                    help="Dry-run: fetch the first N pool rows via the HF "
                         "datasets-server REST API instead of `datasets` streaming.")
    ap.add_argument("--target_counts", default=",".join(str(PAPER_COUNTS[d]) for d in range(1, 6)),
                    help="Comma list of per-diff caps (paper counts by default); "
                         "'none' disables trimming.")
    ap.add_argument("--max_per_diff", type=int, default=None,
                    help="Additional hard cap per difficulty (e.g. 1000 for the "
                         "reduced-budget variant).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_emit", action="store_true",
                    help="Report binning only; write nothing.")
    args = ap.parse_args(argv)

    if str(args.target_counts).lower() in ("none", ""):
        targets = None
    else:
        vals = [int(x) for x in str(args.target_counts).split(",")]
        if len(vals) != 5:
            ap.error("--target_counts needs 5 comma-separated values (or 'none')")
        targets = dict(zip(range(1, 6), vals))

    if args.rows_api_limit is not None:
        print(f"[source] datasets-server rows API, first {args.rows_api_limit} rows (dry run)")
        rows = iter_pool_rows_api(args.rows_api_limit)
    else:
        print(f"[source] `datasets` streaming of {POOL_DATASET}"
              + (f" (first {args.limit} rows)" if args.limit else " (full pool, ~1.6M rows)"))
        rows = iter_pool_rows_datasets(args.limit)

    bins = collect_questions(rows)
    trimmed = trim_bins(bins, targets, args.max_per_diff, args.seed)
    report(bins, trimmed)

    partial = args.rows_api_limit is not None or args.limit is not None
    if partial:
        print("[note] partial stream -- counts above are NOT the full-pool counts.")
    if args.no_emit:
        print("[emit] skipped (--no_emit)")
        return 0
    emit(trimmed, args.data_root, args.models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
