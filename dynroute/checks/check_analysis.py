"""Equivalence checks: dynroute.analysis / analysis_extract reproduce the stored intermediate outputs.

    DYNROUTE_RAW=<raw dir> DYNROUTE_MMLU=<queries dir> DYNROUTE_MMLU_HOST=<scan + anchors dir> \\
        python -m dynroute.checks.check_analysis            (numpy; CPU; ~5 min)

1. flip_pairs + balanced_sample == reverse_pairs_scan.json and the 500 + 500 pairs of ood_stats_cosdot.json
   (inputs: the three GSM8K supervision files of scripts/mdx/wrap_flip_geom.sh, in DYNROUTE_RAW)
2. cycle_labels == the meta of b3_mmlu_q35_queries{,_graded,_all}.npz (from the scan b3_mmlu_q35_scan/scan.shard*.jsonl)
3. residualize + best_match (+ center_means) == the S1, a*, t*, S1 at b0 of the stored MMLU search rows
   (queries b3_mmlu_q35_queries.npz, chains b3_mmlu_q35_anchors/), uncentred and centred
On llmc-gpu-2: DYNROUTE_RAW=../raw DYNROUTE_MMLU=../mmlu/in DYNROUTE_MMLU_HOST=../mmlu/host (paper_verify/t34).
Also checked once (see the table scripts): decision_point_alignment on llmc-gpu-1 (Table 3b), ood_pairs from
the full trajectory cache hs_cache_ds (Table 4).
"""
import glob
import json
import os

import numpy as np

from dynroute import analysis as A
from dynroute import analysis_extract as X

RAW, MMLU, HOST = (os.environ[k] for k in ("DYNROUTE_RAW", "DYNROUTE_MMLU", "DYNROUTE_MMLU_HOST"))
DS = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1/merged_mcts_samples.json"   # path inside a search dir


def check_flip_pairs():
    """Check 1: flip_pairs on the three GSM8K supervision files, then balanced_sample (Table 4 controls)."""
    # the merged 399 MB train file is read as its 8 shards (merge = concatenation in shard order)
    train = {"samples": [s for f in sorted(glob.glob(f"{RAW}/mcts_gsm8k_train_direct/{DS[:-5]}.shard*.json"))
                         for s in json.load(open(f))["samples"]]}           # DS[:-5]: DS without ".json"
    sup = [train] + [json.load(open(f"{RAW}/{d}/{DS}")) for d in ("mcts_gsm8k_direct", "mcts_gsm8k_deep")]
    got = X.flip_pairs(sup)
    ref = json.load(open(f"{RAW}/reverse_pairs_scan.json"))
    keys = ("id", "block", "block_len", "block_count", "n_skip", "exec_len", "path", "path_off")   # fields compared
    for d, k in (("fix", "forward_fix"), ("break", "reverse_break")):    # our name, the stored file's name
        assert [{x: r[x] for x in keys} for r in got[d]] == [{x: r[x] for x in keys} for r in ref[k]], d
    print(f"PASS flip_pairs: {len(got['fix'])} fix / {len(got['break'])} break pairs identical")
    # (direction, problem, exit layer b1) of the sampled pairs, fix first, in the stored rows' order
    sample = [(d, r["id"], r["block"][1]) for d in ("fix", "break") for r in X.balanced_sample(got[d])]
    rows = json.load(open(f"{RAW}/ood_stats_cosdot.json"))["rows"]
    assert sample == [(r["direction"], r["pid"], r["b1"]) for r in rows]
    print(f"PASS balanced_sample: the {len(rows)} pairs of Table 4's controls, same order")


def check_cycle_labels():
    """Check 2: cycle_labels in each mode == the meta (labelled cycles, in order) of the stored query files."""
    seen, scan = set(), []
    for f in sorted(glob.glob(f"{HOST}/b3_mmlu_q35_scan/scan.shard*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["id"] not in seen:                        # a resumed shard repeats items: keep the first
                seen.add(r["id"]); scan.append(r)
    # the item ids of split_items.txt (the 32 items of the 'all' set)
    split = {l.strip() for l in open(f"{MMLU}/b3_mmlu_q35/split_items.txt") if l.strip()}
    key = lambda m: (m["id"], m["direction"], m["b0"], m["b1"], m["block_len"])
    # (file suffix, mode, scan records): the 'all' set was built only for the items of split_items.txt
    for npz, mode, recs in (("", "binary", scan), ("_graded", "graded", scan),
                            ("_all", "all", [r for r in scan if r["id"] in split])):
        meta = json.loads(str(np.load(f"{MMLU}/b3_mmlu_q35_queries{npz}.npz", allow_pickle=True)["meta"]))
        assert [key(m) for m in X.cycle_labels(recs, mode)] == [key(m) for m in meta], mode
        print(f"PASS cycle_labels {mode}: {len(meta)} queries")


def check_search(n_queries=40):
    """Check 3: residualize + best_match (+ center_means) == the stored search rows, for the first n_queries
    queries against every chain of their item, uncentred and centred."""
    z = np.load(f"{MMLU}/b3_mmlu_q35_queries.npz", allow_pickle=True)
    C, meta = z["C"].astype(np.float32), json.loads(str(z["meta"]))       # C: (N, H) queries
    R = A.residualize(C, [m["id"] for m in meta])                         # (N, H) residualised unit queries
    man = [json.loads(l) for l in open(f"{HOST}/b3_mmlu_q35_anchors/manifest.jsonl")]
    chains = {}                                                           # item -> anchor-file keys of its chains
    # whole-chain records (those with a sample index), ordered by sample index: the search's chain order
    for r in sorted((r for r in man if r.get("sample") is not None), key=lambda r: r["sample"]):
        chains.setdefault(str(r["pid"]), []).append(r["key"])
    load = lambda k: np.load(f"{HOST}/b3_mmlu_q35_anchors/{k}.npy").astype(np.float32)   # (D + 1, T, H)
    # centring means over every chain, for every block width that occurs among the queries
    center = A.center_means((load(k) for ks in chains.values() for k in ks), sorted({m["block_len"] for m in meta}))
    for name, cen in (("raw", None), ("centered", center)):
        # stored rows: one per (query, chain), queries in meta order; i walks them, n counts the checked searches
        rows, i, n = json.load(open(f"{MMLU}/b3_mmlu_search_{name}.json"))["rows"], 0, 0
        for qi, m in enumerate(meta[:n_queries]):
            for k in chains.get(m["id"], []):
                s1, a, t, s1b0 = A.best_match(R[qi], load(k), m["block_len"], m["b0"], cen)
                r = rows[i]; i += 1
                assert (r["id"], r["a_star"], r["t_star"]) == (m["id"], a, t), (name, qi)
                assert abs(r["S1"] - s1) < 1e-5 and abs(r["S1_at_b0"] - s1b0) < 1e-5, (name, qi, r["S1"], s1)
                n += 1
        print(f"PASS best_match {name}: {n} searches (first {n_queries} queries x their chains)")


def check_cycle_query():
    """C rows of queries_all for the items whose trajectories were copied to HOST/hs_sub (from b3_hs_cache_mmlu)."""
    z = np.load(f"{MMLU}/b3_mmlu_q35_queries_all.npz", allow_pickle=True)
    C, meta = z["C"], json.loads(str(z["meta"]))
    # cached trajectory of (item, program): (len(path), H)
    traj = lambda i, path: np.load(f"{HOST}/hs_sub/{X.cache_key(i, path)}.npy").astype(np.float32)
    n = 0
    for c, m in zip(C, meta):
        if os.path.exists(f"{HOST}/hs_sub/{X.cache_key(m['id'], list(range(32)))}.npy"):   # item was copied
            # C from the loop trajectory and the standard-pass trajectory (Qwen3.5-9B: 32 layers)
            q = X.cycle_query(traj(m["id"], X.loop_path(32, m["b0"], m["block_len"])), traj(m["id"], list(range(32))),
                              m["b0"], m["block_len"])
            assert np.array_equal(q, c), m
            n += 1
    print(f"PASS cycle_query: {n} queries bit-identical")


if __name__ == "__main__":
    check_flip_pairs()
    check_cycle_labels()
    check_cycle_query()
    check_search()
