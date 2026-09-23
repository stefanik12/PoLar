#!/usr/bin/env python3
"""Dr.LLM few-shot label adapter: banked per-subject MCTS search + banked
gold-evidence matrices -> Dr.LLM router-training labels on the MMLU few-shot
bed (49 subjects x 10 leave-one-demo-out fit items).

Per fit item ("{subject}-fit{i}-ord0"): among the subject's top-10 searched
layer paths whose teacher-forced greedy_match on THAT item is 1
(compare_programs.py --gold_evidence rows, route ids "S_{subject}_k{K}"),
pick the winner by the Dr.LLM criterion -- min over (path length, distinct
layers) -- and convert it to per-layer labels y in {0,1,2} with
llm_depth_router.drllm.path_to_labels (clamps counts > 2, reported).  Items
with zero valid paths are dropped (paper-consistent "solvable only").

Output rows mirror scripts/baselines/drllm/label_gen.py's labels.*.jsonl
schema exactly (question / dataset / answer / best_path / labels /
original_correct / mcts_correct / improved / model_path / scaffold /
is_instruct) so features.py consumes them unchanged; dataset name is
"mmlu_fewshot".  The emitted "question" is the fit question plus the
immediate-mode instruction suffix -- the exact USER-turn content under which
greedy_match was measured (compare_programs immediate scaffold) and under
which eval_mmlu.py routes at test time (--no_instr_suffix disables).

Evidence may be missing arms: k dirs {ev_root}/{tag}_ev_k{K} absent or
incomplete, and the identity path's own correctness (source of
original_correct / improved) when no identity-evidence dir
({tag}_ev_identity | {tag}_mmlu_idev | {tag}_idev under --ev_root, or
--id_ev_dir) exists and the identity path is not among a subject's top-10.
A machine-readable manifest {tag: [k..., "identity"?]} of gold_evidence
passes still needed is written to --needed_out, and the deterministic route
files a driver needs to run them (cand routes + per-k maps + identity
routes/map, ids "S_{task}_k{K}" -- the existing pipelines' convention) are
rebuilt from the search JSONs into <out_dir>/routes/.

Class weights: train_router.py recomputes effective-number class weights from
the label tensors inside the feature files (counts = (Ytr == c).sum() over
its train split), so the n_skip/n_execute/n_repeat stats emitted here are
informational -- no glue is needed.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

# compare_programs.py immediate-mode user-turn suffix (math task), verbatim.
INSTR_SUFFIX = "\n\nGive the final answer directly."
IDENTITY_ROUTE_IDS = {"identity", "full"}
ID_EV_DIR_SUFFIXES = ("_ev_identity", "_mmlu_idev", "_idev")

# model family -> drllm.LABEL_SCAFFOLDS key (order matters: qwen3.5 < qwen3)
_SCAFFOLD_PATTERNS = (
    ("gemma-4", "gemma4"), ("gemma4", "gemma4"),
    ("ministral", "ministral3"),
    ("qwen3.5", "qwen3_5"), ("qwen3_5", "qwen3_5"),
    ("r1-distill", "r1"), ("deepseek-r1", "r1"),
    ("smollm3", "smollm3"),
    ("qwen3", "qwen3"),
    ("llama", "none"),
)


def infer_scaffold(model_path: str) -> str:
    m = str(model_path).lower()
    for pat, sc in _SCAFFOLD_PATTERNS:
        if pat in m:
            return sc
    return "none"


def load_fit(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate item ids in {path}")
    return rows


def load_search(search_dir, depth, max_k, log):
    """{task: [{k, path, len, n_distinct, reward, p_gold_items}, ...]}"""
    tops = {}
    n_field_mismatch = 0
    for f in sorted(glob.glob(os.path.join(search_dir, "*.json"))):
        try:
            j = json.load(open(f))
        except json.JSONDecodeError:
            raise ValueError(f"unparseable search JSON {f}")
        if not isinstance(j, dict) or "task" not in j or "top" not in j:
            log(f"[search] {os.path.basename(f)}: not a search JSON, skipped")
            continue
        t = str(j["task"])
        if t in tops:
            raise ValueError(f"duplicate task {t!r} in {search_dir}")
        cands = []
        for k, c in enumerate(j["top"][:max_k]):
            path = [int(x) for x in c["path"]]
            if not path or min(path) < 0 or max(path) >= depth:
                raise ValueError(
                    f"{t} k{k}: path layer out of range for depth {depth}")
            if (c.get("len") is not None and int(c["len"]) != len(path)) or \
               (c.get("n_distinct") is not None
                    and int(c["n_distinct"]) != len(set(path))):
                n_field_mismatch += 1
            cands.append({"k": k, "path": path, "len": len(path),
                          "n_distinct": len(set(path)),
                          "reward": c.get("reward"),
                          "p_gold_items": c.get("p_gold_items")})
        tops[t] = cands
    if not tops:
        raise FileNotFoundError(f"no search JSONs found in {search_dir}")
    if n_field_mismatch:
        log(f"[search] WARNING: {n_field_mismatch} candidates whose stored "
            f"len/n_distinct disagree with their path (recomputed values used)")
    return tops


def read_ev_rows(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "results.shard*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    raise ValueError(f"corrupt jsonl line in {f}")
    return rows


def parse_route_id(rid, tasks):
    """'S_{task}_k{K}' -> (task, K); (None, None) when not of that shape."""
    if not isinstance(rid, str) or not rid.startswith("S_"):
        return None, None
    body, sep, ks = rid[2:].rpartition("_k")
    if not sep or not ks.isdigit() or body not in tasks:
        return None, None
    return body, int(ks)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="model tag (gm31, lm8, ...)")
    ap.add_argument("--search_dir", required=True,
                    help="dir with the 49 per-subject MCTS search JSONs")
    ap.add_argument("--ev_root", default=None,
                    help="root containing {tag}_ev_k{K} evidence dirs "
                         "(and optionally an identity-evidence dir)")
    ap.add_argument("--ev_dirs", nargs="*", default=None,
                    help="explicit evidence dirs (may be missing arms); "
                         "basenames *_ev_k{K} / *_ev_identity / *_mmlu_idev / "
                         "*_idev; overrides --ev_root scanning")
    ap.add_argument("--id_ev_dir", default=None,
                    help="explicit identity-evidence dir (route ids "
                         "'full'/'identity'); overrides the --ev_root scan")
    ap.add_argument("--fit_file", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--needed_out", default=None,
                    help="default: <out_dir>/needed_passes.<tag>.json")
    ap.add_argument("--dataset_name", default="mmlu_fewshot")
    ap.add_argument("--scaffold", default="auto",
                    help="drllm.LABEL_SCAFFOLDS key or 'auto' (from model_path)")
    ap.add_argument("--force_instruct", choices=["instruct", "base", "auto"],
                    default="instruct",
                    help="every roster model is a chat model; 'auto' falls "
                         "back to drllm.get_is_instruct's name heuristic")
    ap.add_argument("--max_k", type=int, default=10)
    ap.add_argument("--no_instr_suffix", action="store_true",
                    help="emit the raw fit question without the "
                         "compare_programs immediate-mode instruction suffix")
    args = ap.parse_args(argv)

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    from llm_depth_router.drllm import (LABEL_SCAFFOLDS, get_is_instruct,
                                        path_to_labels)

    scaffold = (infer_scaffold(args.model_path) if args.scaffold == "auto"
                else args.scaffold)
    if scaffold not in LABEL_SCAFFOLDS:
        ap.error(f"scaffold {scaffold!r} not in drllm.LABEL_SCAFFOLDS "
                 f"{sorted(LABEL_SCAFFOLDS)}")
    is_instruct = (get_is_instruct(args.model_path)
                   if args.force_instruct == "auto"
                   else args.force_instruct == "instruct")
    log(f"[cfg] tag={args.tag} depth={args.depth} scaffold={scaffold} "
        f"is_instruct={is_instruct} dataset={args.dataset_name}")

    fit = load_fit(args.fit_file)
    items_by_subject = {}
    for r in fit:
        items_by_subject.setdefault(str(r["pid"]), []).append(str(r["id"]))
    fit_ids = {str(r["id"]) for r in fit}
    tops = load_search(args.search_dir, args.depth, args.max_k, log)
    missing_subj = sorted(set(items_by_subject) - set(tops))
    if missing_subj:
        raise ValueError(f"fit subjects without a search JSON: {missing_subj}")
    log(f"[inputs] {len(fit)} fit items / {len(items_by_subject)} subjects; "
        f"search: {len(tops)} tasks, "
        f"top sizes {sorted({len(c) for c in tops.values()})}")

    identity_path = list(range(args.depth))
    identity_k = {t: next((c["k"] for c in cands if c["path"] == identity_path),
                          None)
                  for t, cands in tops.items()}

    # --- locate evidence dirs -------------------------------------------------
    k_dirs, id_dirs = {}, []
    if args.ev_dirs is not None:
        for d in args.ev_dirs:
            base = os.path.basename(os.path.normpath(d))
            stem, sep, ks = base.rpartition("_ev_k")
            if sep and ks.isdigit():
                k_dirs[int(ks)] = d
            elif base.endswith(ID_EV_DIR_SUFFIXES):
                id_dirs.append(d)
            else:
                ap.error(f"--ev_dirs entry {d!r}: basename is neither "
                         f"*_ev_k<K> nor one of {ID_EV_DIR_SUFFIXES}")
    elif args.ev_root:
        for k in range(args.max_k):
            k_dirs[k] = os.path.join(args.ev_root, f"{args.tag}_ev_k{k}")
        id_dirs = [os.path.join(args.ev_root, args.tag + s)
                   for s in ID_EV_DIR_SUFFIXES]
    if args.id_ev_dir:
        id_dirs = [args.id_ev_dir]

    # --- per-k evidence: (task, k, item_id) -> greedy_match -------------------
    ev = {}
    n_ev_rows, n_foreign_items = 0, 0
    for k in sorted(k_dirs):
        d = k_dirs[k]
        if not os.path.isdir(d):
            continue
        for r in read_ev_rows(d):
            if r.get("mode") != "gold_evidence":
                continue
            rid = r.get("route_id")
            if rid in IDENTITY_ROUTE_IDS:
                continue  # identity rows are handled by the id_dirs pass
            task, kk = parse_route_id(rid, tops)
            if task is None:
                raise RuntimeError(
                    f"{d}: route_id {rid!r} does not resolve against the "
                    f"current search JSONs -- superseded/foreign evidence?")
            if kk >= len(tops[task]):
                raise RuntimeError(
                    f"{d}: route_id {rid!r} beyond the task's "
                    f"{len(tops[task])} candidates -- superseded evidence?")
            c = tops[task][kk]
            if (int(r.get("n_exec", -1)) != c["len"]
                    or int(r.get("n_distinct", -1)) != c["n_distinct"]):
                raise RuntimeError(
                    f"{d}: row for {rid!r} has n_exec/n_distinct "
                    f"({r.get('n_exec')},{r.get('n_distinct')}) but the "
                    f"search path has ({c['len']},{c['n_distinct']}) -- "
                    f"evidence does not match this search (min3-style "
                    f"superseded matrix?)")
            item = str(r["id"])
            if item not in fit_ids:
                n_foreign_items += 1
                continue
            gm = bool(r["greedy_match"])
            key = (task, kk, item)
            if key in ev and ev[key] != gm:
                raise RuntimeError(f"{d}: conflicting duplicate rows for {key}")
            ev[key] = gm
            n_ev_rows += 1

    # --- identity evidence: item_id -> greedy_match ---------------------------
    idev, idev_src = {}, None
    for d in id_dirs:
        if not os.path.isdir(d):
            continue
        for r in read_ev_rows(d):
            if r.get("mode") != "gold_evidence":
                continue
            if r.get("route_id") not in IDENTITY_ROUTE_IDS:
                continue
            if (int(r.get("n_exec", -1)) != args.depth
                    or int(r.get("n_distinct", -1)) != args.depth):
                raise RuntimeError(
                    f"{d}: identity row with n_exec/n_distinct "
                    f"({r.get('n_exec')},{r.get('n_distinct')}) != depth "
                    f"{args.depth} -- wrong model's identity evidence?")
            item = str(r["id"])
            if item not in fit_ids:
                continue
            gm = bool(r["greedy_match"])
            if item in idev and idev[item] != gm:
                raise RuntimeError(f"{d}: conflicting identity rows for {item}")
            idev[item] = gm
        if idev:
            idev_src = d
            break  # first populated dir wins; do not mix sources
    log(f"[evidence] {n_ev_rows} usable candidate rows "
        f"({n_foreign_items} rows for non-fit items ignored); "
        f"identity evidence: "
        f"{len(idev)} items from {idev_src or 'none'}")

    def identity_correct(subj, item):
        if item in idev:
            return int(idev[item])
        k_id = identity_k.get(subj)
        if k_id is not None:
            gm = ev.get((subj, k_id, item))
            if gm is not None:
                return int(gm)
        return None

    # --- select best valid path per item, convert to labels -------------------
    out_rows, per_k_sel = [], Counter()
    n_no_valid = n_clamped_total = n_identity_unknown = 0
    class_counts = Counter()
    for r in fit:
        item, subj = str(r["id"]), str(r["pid"])
        valid = [c for c in tops[subj]
                 if ev.get((subj, c["k"], item)) is True]
        if not valid:
            n_no_valid += 1
            continue
        best = min(valid, key=lambda c: (c["len"], c["n_distinct"], c["k"]))
        labels, n_clamped = path_to_labels(best["path"], args.depth)
        assert len(labels) == args.depth
        assert all(v in (0, 1, 2) for v in labels)
        n_clamped_total += n_clamped
        per_k_sel[best["k"]] += 1
        class_counts.update(labels)
        oc = identity_correct(subj, item)
        if oc is None:
            n_identity_unknown += 1
        question = (r["question"] if args.no_instr_suffix
                    else r["question"] + INSTR_SUFFIX)
        out_rows.append({
            # label_gen.py labels.*.jsonl schema (features.py contract)
            "question": question,
            "dataset": args.dataset_name,
            "answer": r["answer"],
            "best_path": best["path"],
            "labels": labels,
            "original_correct": oc,
            "mcts_correct": 1,
            "improved": (None if oc is None else oc == 0),
            "model_path": args.model_path,
            "scaffold": scaffold,
            "is_instruct": is_instruct,
            # few-shot bed provenance (ignored by features.py)
            "id": item, "pid": subj,
            "route_id": f"S_{subj}_k{best['k']}", "k": best["k"],
            "path_len": best["len"], "n_distinct": best["n_distinct"],
            "n_valid_paths": len(valid), "n_clamped": n_clamped,
        })

    # features.py dedups by sha1(question): a collision silently drops a row
    qh = Counter(hashlib.sha1(row["question"].encode()).hexdigest()
                 for row in out_rows)
    dupq = {h: n for h, n in qh.items() if n > 1}
    if dupq:
        raise RuntimeError(
            f"{sum(dupq.values()) - len(dupq)} label rows share question "
            f"text -- features.py would silently drop them")

    lab_path = os.path.join(
        args.out_dir, f"labels.{args.dataset_name}.{args.tag}.jsonl")
    tmp = lab_path + ".tmp"
    with open(tmp, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, lab_path)

    # --- needed-passes manifest ------------------------------------------------
    needed = []
    coverage = {}
    for k in range(args.max_k):
        expected = {(t, item) for t, cands in tops.items() if len(cands) > k
                    for item in items_by_subject[t]}
        present = {(t, item) for (t, kk, item) in ev if kk == k}
        n_missing = len(expected - present)
        coverage[f"k{k}"] = {"expected": len(expected),
                             "present": len(expected) - n_missing,
                             "missing": n_missing}
        if n_missing:
            needed.append(k)
    identity_missing = sum(
        1 for r in fit if identity_correct(str(r["pid"]), str(r["id"])) is None)
    if identity_missing:
        needed.append("identity")
    needed_out = args.needed_out or os.path.join(
        args.out_dir, f"needed_passes.{args.tag}.json")
    with open(needed_out, "w") as f:
        json.dump({args.tag: needed}, f, indent=2)

    # --- deterministic route files for the driver's gold_evidence passes ------
    routes_dir = os.path.join(args.out_dir, "routes")
    os.makedirs(routes_dir, exist_ok=True)
    routes, maps = [], {k: {} for k in range(args.max_k)}
    for t in sorted(tops):
        for c in tops[t]:
            rid = f"S_{t}_k{c['k']}"
            routes.append({"id": rid, "type": "mcts", "path": c["path"],
                           "reward": c["reward"],
                           "p_gold_items": c["p_gold_items"]})
            maps[c["k"]][t] = rid
    json.dump(routes, open(os.path.join(
        routes_dir, f"{args.tag}_cand_routes.json"), "w"))
    for k, m in maps.items():
        json.dump(m, open(os.path.join(
            routes_dir, f"{args.tag}_k{k}map.json"), "w"))
    json.dump([{"id": "identity", "type": "full", "path": identity_path}],
              open(os.path.join(
                  routes_dir, f"{args.tag}_identity_routes.json"), "w"))
    json.dump({t: "identity" for t in sorted(tops)},
              open(os.path.join(routes_dir, f"{args.tag}_idmap.json"), "w"))

    # --- stats ------------------------------------------------------------------
    stats = {
        "tag": args.tag, "model_path": args.model_path, "depth": args.depth,
        "dataset": args.dataset_name, "scaffold": scaffold,
        "is_instruct": is_instruct,
        "n_fit_items": len(fit), "n_emitted": len(out_rows),
        "n_dropped_no_valid_path": n_no_valid,
        "n_skip": class_counts[0], "n_execute": class_counts[1],
        "n_repeat": class_counts[2],
        "n_clamped_layer_counts": n_clamped_total,
        "selected_k_histogram": {str(k): per_k_sel[k]
                                 for k in sorted(per_k_sel)},
        "identity_in_top_subjects": sum(
            1 for v in identity_k.values() if v is not None),
        "identity_evidence_dir": idev_src,
        "n_identity_unknown_emitted": n_identity_unknown,
        "evidence_coverage": coverage,
        "needed_passes": needed,
        "class_weight_note": ("train_router.py recomputes effective-number "
                              "weights from the label tensors in the feature "
                              "files; these counts are informational"),
    }
    stats_path = os.path.join(args.out_dir, f"stats.{args.tag}.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    log(f"[labels] {len(out_rows)}/{len(fit)} items -> {lab_path} "
        f"({n_no_valid} dropped: no valid path)")
    log(f"[classes] n_skip={class_counts[0]} n_execute={class_counts[1]} "
        f"n_repeat={class_counts[2]} clamped={n_clamped_total}")
    log(f"[needed] {json.dumps({args.tag: needed})} -> {needed_out}")
    log(f"[stats] -> {stats_path}")
    log(f"[routes] rebuilt under {routes_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
