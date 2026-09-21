#!/usr/bin/env python3
"""Build the MindSkip / Router-Tuning calibration set (frozen spec: 5,000 samples).

The paper trains routers on the Llama-Pro SFT mix -- vicuna_sharegpt x2.9,
evol_instruct x1, slim_orca x1, meta_math_qa x1, evol_code_alpaca x1 --
shuffled with seed 233, then takes the first `max_train_samples` rows
(``datasets.select(range(n))`` in the official trainer, i.e. NO re-shuffle).

The official repo (CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths) ships the
reformatted data as zips, so this script REUSES those artifacts instead of
re-deriving them:

  --source mixed    (default) download data/mixed/data.jsonl.zip -- the output
                    of their entrypoints/data/mix_datasets.py (portions + seed
                    233 shuffle already applied) -- and keep the first N rows.
  --source rebuild  download the five data/reformatted/<name>/data.jsonl.zip
                    artifacts and re-run the official mixing logic locally
                    (replicate_elements portions, random.seed(233), shuffle),
                    then keep the first N rows. Byte-equivalent inputs, same
                    RNG discipline as mix_datasets.py.
  --source alpaca   documented fallback: first N rows of the official
                    reformatted alpaca file (data/reformatted/alpaca/data.jsonl,
                    shipped unzipped) -- matches the official demo config.

If GitHub is unreachable, the same five datasets can be re-sourced from HF and
pushed through the official reformat converters
(entrypoints/data/reformat_datasets.py):
  vicuna_sharegpt : anon8231489123/ShareGPT_Vicuna_unfiltered
                    (ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json)
  evol_instruct   : WizardLMTeam/WizardLM_evol_instruct_V2_196k
  slim_orca       : Open-Orca/SlimOrca
  meta_math_qa    : meta-math/MetaMathQA
  evol_code_alpaca: theblackcat102/evol-codealpaca-v1
(not automated here -- the shipped zips are the canonical artifact).

Output: JSONL rows ``{"dataset", "id", "messages": [{role, content}, ...]}``.
Tokenisation into the literal "<|user|>\\n...<|assistant|>\\n..." + EOS format
with the assistant-token loss mask is model-specific and happens in
scripts/baselines/train_mindskip.py.
"""
import argparse
import io
import json
import os
import random
import sys
import urllib.request
import zipfile

REPO_RAW = ("https://github.com/CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths"
            "/raw/main/")

# official mix_datasets.py constants (order matters: RNG is seeded once and
# datasets are replicated in this order before the final shuffle)
DATASET_NAMES = ("vicuna_sharegpt", "evol_instruct", "slim_orca",
                 "meta_math_qa", "evol_code_alpaca")
MIX_PORTION = {"vicuna_sharegpt": 2.9, "evol_instruct": 1.0, "slim_orca": 1.0,
               "meta_math_qa": 1.0, "evol_code_alpaca": 1.0}


def _download(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[cache] {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[download] {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _iter_jsonl_from_zip(zip_path: str):
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".jsonl")]
        if not members:
            raise ValueError(f"no .jsonl member inside {zip_path}: {zf.namelist()}")
        with zf.open(members[0]) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                line = line.strip()
                if line:
                    yield json.loads(line)


def replicate_elements(elements, portion):
    """Official mix_datasets.replicate_elements, verbatim semantics."""
    if portion <= 0:
        return []
    integer_part = int(portion)
    fractional_part = portion - integer_part
    replicated = list(elements) * integer_part
    if fractional_part > 0 and elements:
        sampled_size = int(len(elements) * fractional_part)
        if sampled_size > 0:
            replicated.extend(random.sample(elements, sampled_size))
    return replicated


def _validate(rows, n):
    if len(rows) < n:
        raise SystemExit(f"only {len(rows)} rows available, need {n}")
    bad = [i for i, r in enumerate(rows[:n])
           if not isinstance(r.get("messages"), list) or not r["messages"]]
    if bad:
        raise SystemExit(f"{len(bad)} rows without a 'messages' list (first: {bad[0]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mindskip_calib.jsonl")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=233,
                    help="mix shuffle seed (official mix_datasets.py default)")
    ap.add_argument("--source", default="mixed", choices=["mixed", "rebuild", "alpaca"])
    ap.add_argument("--cache_dir", default=os.environ.get("MINDSKIP_DATA_CACHE",
                                                          "/tmp/mindskip_data"))
    args = ap.parse_args()

    if args.source == "mixed":
        zp = _download(REPO_RAW + "data/mixed/data.jsonl.zip",
                       os.path.join(args.cache_dir, "mixed_data.jsonl.zip"))
        rows = []
        for r in _iter_jsonl_from_zip(zp):   # pre-shuffled (seed 233) by the authors
            rows.append(r)
            if len(rows) >= args.n:
                break
        if len(rows) < args.n:
            raise SystemExit(f"official mixed file has only {len(rows)} rows (< {args.n})")
    elif args.source == "rebuild":
        random.seed(args.seed)               # official: seeded ONCE before replication
        rows = []
        for name in DATASET_NAMES:
            zp = _download(REPO_RAW + f"data/reformatted/{name}/data.jsonl.zip",
                           os.path.join(args.cache_dir, f"{name}.jsonl.zip"))
            data = list(_iter_jsonl_from_zip(zp))
            rep = replicate_elements(data, MIX_PORTION[name])
            print(f"[{name}] {len(data)} rows x{MIX_PORTION[name]} -> {len(rep)}")
            rows.extend(rep)
        random.shuffle(rows)
        rows = rows[:args.n]
    else:  # alpaca fallback: shipped unzipped; official demo uses select(range(n))
        fp = _download(REPO_RAW + "data/reformatted/alpaca/data.jsonl",
                       os.path.join(args.cache_dir, "alpaca.jsonl"))
        rows = []
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
                if len(rows) >= args.n:
                    break

    _validate(rows, args.n)
    rows = rows[:args.n]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"dataset": r.get("dataset", args.source),
                                "id": r.get("id", ""),
                                "messages": r["messages"]},
                               ensure_ascii=False) + "\n")
    n_turns = sum(len(r["messages"]) for r in rows)
    srcs = {}
    for r in rows:
        srcs[r.get("dataset", "?")] = srcs.get(r.get("dataset", "?"), 0) + 1
    print(f"[out] {args.out}: {len(rows)} samples, {n_turns} turns, source={args.source}")
    print(f"[mix] {json.dumps(dict(sorted(srcs.items(), key=lambda kv: -kv[1])), indent=None)[:400]}")


if __name__ == "__main__":
    sys.exit(main())
