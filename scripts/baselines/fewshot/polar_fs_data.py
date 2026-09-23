#!/usr/bin/env python3
"""Build the FEW-SHOT PoLar supervision corpus from the MMLU fit bed.

Converts the banked per-subject MCTS searches (49 JSONs: {task, n_evals,
top:[{path,len,n_distinct,n_repeat,reward,answer,p_gold_items}], full_reward})
plus the banked gold-evidence matrices (out/{tag}_ev_k{0..9}/results.shard*.jsonl
rows with id / route_id "S_{subject}_k{k}" / greedy_match) into ONE
`merged_mcts_samples.json` in the exact schema `polar/data.py` consumes:

  {"samples": [{id, question, gt_ans, answer, initial_score,
                initial_transition, final_valid_transitions,
                final_invalid_transitions, mcts_stats, evaluated}, ...]}

FROZEN design decisions (few-shot per-domain baseline branch):
  * supervision correctness = per-item `greedy_match` (teacher-forced argmax
    == gold at every position). A path is valid FOR A SPECIFIC fit item iff
    its greedy_match on that item is 1.
  * final_valid_transitions   = the subject's top-10 paths with greedy_match=1
    on this item; final_invalid_transitions = the REST of the top-10 (identity
    is only added implicitly when it is itself among the top-10).
  * items with zero valid paths are dropped (paper-consistent "solvable only").
  * one corpus per model, all 49 subjects jointly; few-shot character comes
    from the supervision size (<=490 items), not per-subject models.
  * deterministic route ids "S_{task}_k{k}" rebuilt from the search JSONs
    (identical to the lm8/gm26/gm31 evidence-matrix pipelines).

Missing evidence: --ev_root may lack any/all {tag}_ev_k{k} arms. Every
(item, route) label that cannot be resolved marks its k as "needed"; identity
correctness (initial_score) that cannot be resolved from the top-10 ev rows or
--identity_ev_dir adds "identity". The machine-readable manifest
  {tag: [k, ..., "identity"?]}
is always written (empty list == complete). The corpus is written ONLY when
all items are fully resolved -- the driver runs compare_programs.py
--gold_evidence for the needed passes (route files + per-k maps + identity
pool/map are emitted under {out_root}/{tag}_routes/ for exactly that) and
re-runs this converter.

Stale-evidence guard: gold_evidence rows carry n_exec/n_distinct/n_repeat of
the path they actually ran; rows that contradict the rebuilt route's path are
treated as MISSING (superseded search), not silently trusted.

Output layout: {out_root}/{model_path}/dart-math-diff-1/merged_mcts_samples.json
(single-diff few-shot corpus; train with run_polar.py --target_diff 1).
Sample order is deterministically shuffled (--seed, default 233 like
mindskip_fs_data.py) so the fractional 62.5/12.5/25 train/val/test slices are
subject-mixed rather than whole-subject blocks; --no_shuffle keeps fit order.

Example (gm31, evidence banked):
  python scripts/baselines/fewshot/polar_fs_data.py --tag gm31 \
    --search_dir /data/llmc-michal/PP2/out/gm31_mcts \
    --ev_root /data/llmc-michal/PP2/out \
    --fit_file data/mmlu_fit.jsonl \
    --model_path google/gemma-4-31B-it --depth 60 \
    --out_root /tmp/fs_polar \
    --identity_ev_dir /data/llmc-michal/PP2/out/gm31_mmlu_idev
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

N_TOP = 10


def log(msg):
    print(msg, flush=True)


def load_fit_items(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for field in ("id", "pid", "question", "answer"):
                if field not in r:
                    raise SystemExit(f"{path}:{ln}: missing field '{field}'")
            if not str(r["question"]).strip():
                raise SystemExit(f"{path}:{ln}: empty question ({r['id']})")
            if not str(r["answer"]).strip():
                raise SystemExit(f"{path}:{ln}: empty answer ({r['id']})")
            items.append(r)
    ids = [r["id"] for r in items]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate ids in {path}")
    return items


def load_search(search_dir, depth):
    """-> {task: [(rid, path, top_entry), ...]}, {task: search_json}"""
    files = sorted(glob.glob(os.path.join(search_dir, "*.json")))
    routes_by_task, search_by_task = {}, {}
    for f in files:
        j = json.load(open(f))
        task = j.get("task")
        top = j.get("top")
        if task is None or not isinstance(top, list):
            log(f"[warn] {f}: not a search JSON (no task/top), skipped")
            continue
        rts = []
        for k, cand in enumerate(top[:N_TOP]):
            path = [int(x) for x in cand["path"]]
            if not path or max(path) >= depth or min(path) < 0:
                raise SystemExit(
                    f"{f}: top-{k} path has layer index outside [0,{depth}) "
                    f"-- wrong --depth for this search?")
            rts.append((f"S_{task}_k{k}", path, cand))
        routes_by_task[task] = rts
        search_by_task[task] = j
    return routes_by_task, search_by_task


def write_route_files(routes_by_task, depth, tag, out_dir):
    """Rebuild deterministic route files + per-k maps + identity pool/map
    (same convention as the lm8/gm26/gm31 evidence pipelines)."""
    os.makedirs(out_dir, exist_ok=True)
    routes, maps = [], {k: {} for k in range(N_TOP)}
    for task in sorted(routes_by_task):
        for k, (rid, path, cand) in enumerate(routes_by_task[task]):
            routes.append({"id": rid, "type": "mcts", "path": path,
                           "reward": cand.get("reward"),
                           "p_gold_items": cand.get("p_gold_items")})
            maps[k][task] = rid
    paths = {"routes": os.path.join(out_dir, f"{tag}_cand_routes.json")}
    json.dump(routes, open(paths["routes"], "w"))
    for k, m in maps.items():
        p = os.path.join(out_dir, f"{tag}_k{k}map.json")
        json.dump(m, open(p, "w"))
        paths[f"k{k}map"] = p
    paths["full_pool"] = os.path.join(out_dir, f"{tag}_full_pool.json")
    json.dump([{"id": "full", "type": "full", "path": list(range(depth))}],
              open(paths["full_pool"], "w"))
    paths["idmap"] = os.path.join(out_dir, f"{tag}_idmap.json")
    json.dump({t: "full" for t in sorted(routes_by_task)},
              open(paths["idmap"], "w"))
    log(f"[routes] {len(routes)} routes -> {paths['routes']} "
        f"(+ k0..k{N_TOP - 1} maps, identity pool/map) in {out_dir}")
    return paths


def read_ev_dir(ev_dir):
    """-> {(item_id, route_id): row} from results.shard*.jsonl (gold_evidence
    rows only). First row wins; conflicting duplicate greedy_match warns."""
    out = {}
    n_rows = n_conflict = 0
    for rf in sorted(glob.glob(os.path.join(ev_dir, "results.shard*.jsonl"))):
        with open(rf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("mode") != "gold_evidence":
                    continue
                key = (str(r.get("id")), str(r.get("route_id")))
                n_rows += 1
                if key in out:
                    if bool(out[key]["greedy_match"]) != bool(r.get("greedy_match")):
                        n_conflict += 1
                    continue
                out[key] = r
    if n_conflict:
        log(f"[warn] {ev_dir}: {n_conflict} duplicate rows with CONFLICTING "
            f"greedy_match (kept first occurrence)")
    return out, n_rows


def row_matches_route(row, path):
    """Stale-evidence guard: gold_evidence rows record n_exec/n_distinct/
    n_repeat of the path they ran; require agreement with the rebuilt route."""
    try:
        if row.get("n_exec") is not None and int(row["n_exec"]) != len(path):
            return False
        if row.get("n_distinct") is not None and int(row["n_distinct"]) != len(set(path)):
            return False
        if row.get("n_repeat") is not None and \
                int(row["n_repeat"]) != len(path) - len(set(path)):
            return False
    except (TypeError, ValueError):
        return False
    return True


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="model tag (ev dirs {tag}_ev_k{k})")
    ap.add_argument("--search_dir", required=True,
                    help="dir with the 49 per-subject MCTS search JSONs")
    ap.add_argument("--ev_root", required=True,
                    help="dir containing {tag}_ev_k{0..9} subdirs; arms may be missing")
    ap.add_argument("--fit_file", required=True, help="data/mmlu_fit.jsonl")
    ap.add_argument("--model_path", required=True,
                    help="HF id; corpus goes to {out_root}/{model_path}/dart-math-diff-1/")
    ap.add_argument("--depth", type=int, required=True, help="decoder layer count")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--needed_out", default=None,
                    help="needed-passes manifest path "
                         "(default {out_root}/{tag}_needed_passes.json)")
    ap.add_argument("--identity_ev_dir", default=None,
                    help="gold_evidence dir for the identity route (e.g. "
                         "{tag}_mmlu_idev); used when identity is not in the "
                         "subject's top-10, cross-checked when it is")
    ap.add_argument("--seed", type=int, default=233,
                    help="deterministic sample shuffle so the fractional "
                         "train/val/test slices are subject-mixed")
    ap.add_argument("--no_shuffle", action="store_true",
                    help="keep fit-file order (subject-blocked; the test tail "
                         "becomes whole held-out subjects)")
    args = ap.parse_args()

    identity = list(range(args.depth))

    items = load_fit_items(args.fit_file)
    subjects = sorted({r["pid"] for r in items})
    per_subj = collections.Counter(r["pid"] for r in items)
    log(f"[fit] {len(items)} items, {len(subjects)} subjects, "
        f"items/subject={sorted(set(per_subj.values()))}")

    routes_by_task, search_by_task = load_search(args.search_dir, args.depth)
    missing_search = [s for s in subjects if s not in routes_by_task]
    if missing_search:
        raise SystemExit(f"[search] no search JSON for subjects: {missing_search}")
    id_in_top = {t: next((k for k, (_, p, _) in enumerate(routes_by_task[t])
                          if p == identity), None)
                 for t in subjects}
    n_id = sum(1 for v in id_in_top.values() if v is not None)
    log(f"[search] {len(routes_by_task)} subjects from {args.search_dir}; "
        f"top-{N_TOP} each; identity in top-{N_TOP} for {n_id}/{len(subjects)} subjects")

    route_paths = write_route_files(routes_by_task, args.depth, args.tag,
                                    os.path.join(args.out_root, f"{args.tag}_routes"))

    # ---- evidence matrices (arms may be missing / partial / stale) ----
    ev = {}           # (item_id, route_id) -> row
    present_ks = []
    for k in range(N_TOP):
        d = os.path.join(args.ev_root, f"{args.tag}_ev_k{k}")
        if not os.path.isdir(d):
            log(f"[ev] k{k}: MISSING ({d})")
            continue
        rows, n = read_ev_dir(d)
        ev.update(rows)
        present_ks.append(k)
        log(f"[ev] k{k}: {len(rows)} unique (item,route) labels from {n} rows")

    id_ev = {}        # item_id -> row (identity route pass)
    if args.identity_ev_dir:
        rows, n = read_ev_dir(args.identity_ev_dir)
        for (item_id, rid), r in rows.items():
            if item_id in id_ev and \
                    bool(id_ev[item_id]["greedy_match"]) != bool(r["greedy_match"]):
                log(f"[warn] identity_ev_dir: conflicting greedy_match for {item_id}")
                continue
            id_ev.setdefault(item_id, r)
        log(f"[identity-ev] {len(id_ev)} item labels from {args.identity_ev_dir}")

    # ---- per-item labeling ----
    needed_ks = set()
    need_identity = False
    n_stale = 0
    samples, kept_valid_counts = [], []
    n_unresolved = n_dropped = 0
    kept_by_subj = collections.Counter()
    id_cross_agree = id_cross_mismatch = 0
    n_id_valid = 0

    for it in items:
        task, item_id = it["pid"], str(it["id"])
        valid, invalid = [], []
        unresolved = False
        for k, (rid, path, _) in enumerate(routes_by_task[task]):
            row = ev.get((item_id, rid))
            if row is not None and not row_matches_route(row, path):
                n_stale += 1
                row = None
            if row is None:
                needed_ks.add(k)
                unresolved = True
                continue
            (valid if bool(row["greedy_match"]) else invalid).append(path)

        # identity correctness -> initial_score
        id_gm = None
        k_id = id_in_top[task]
        if k_id is not None:
            rid = routes_by_task[task][k_id][0]
            row = ev.get((item_id, rid))
            if row is not None and row_matches_route(row, identity):
                id_gm = bool(row["greedy_match"])
        idev_row = id_ev.get(item_id)
        if idev_row is not None and row_matches_route(idev_row, identity):
            if id_gm is None:
                id_gm = bool(idev_row["greedy_match"])
            else:
                if id_gm == bool(idev_row["greedy_match"]):
                    id_cross_agree += 1
                else:
                    id_cross_mismatch += 1
                    log(f"[warn] identity greedy_match mismatch top-10 ev vs "
                        f"identity_ev_dir on {item_id} (keeping top-10 ev)")
        if id_gm is None:
            if k_id is None:
                need_identity = True
            unresolved = True

        if unresolved:
            n_unresolved += 1
            continue
        if not valid:
            n_dropped += 1
            continue

        n_id_valid += int(bool(id_gm))
        kept_valid_counts.append(len(valid))
        kept_by_subj[task] += 1
        sj = search_by_task[task]
        samples.append({
            "id": item_id,
            "pid": task,
            "question": it["question"],
            "gt_ans": str(it["answer"]),
            "answer": str(it["answer"]),
            "initial_score": 1.0 if id_gm else 0.0,
            "initial_transition": list(identity),
            "final_valid_transitions": valid,
            "final_invalid_transitions": invalid,
            "mcts_stats": {
                "task": task,
                "n_evals": sj.get("n_evals"),
                "full_reward": sj.get("full_reward"),
                "n_top": len(routes_by_task[task]),
                "n_valid": len(valid),
                "n_invalid": len(invalid),
                "identity_in_top10": k_id is not None,
                "supervision": "greedy_match",
            },
            "evaluated": True,
        })

    # ---- needed-passes manifest: {tag: [k, ..., "identity"?]} ----
    needed = sorted(needed_ks)
    if need_identity:
        needed.append("identity")
    needed_out = args.needed_out or os.path.join(
        args.out_root, f"{args.tag}_needed_passes.json")
    os.makedirs(os.path.dirname(os.path.abspath(needed_out)) or ".", exist_ok=True)
    json.dump({args.tag: needed}, open(needed_out, "w"), indent=1)
    log(f"[needed] {json.dumps({args.tag: needed})} -> {needed_out}")
    if needed:
        log(f"[needed] fill with: compare_programs.py --gold_evidence "
            f"--problems {args.fit_file} --routes_file {route_paths['routes']} "
            f"--route_map {args.tag}_routes/{args.tag}_k{{k}}map.json "
            f"-> {args.ev_root}/{args.tag}_ev_k{{k}} "
            f"(identity: --routes_file {route_paths['full_pool']} "
            f"--route_map {route_paths['idmap']})")
    if n_stale:
        log(f"[warn] {n_stale} ev rows contradicted the rebuilt route paths "
            f"(n_exec/n_distinct/n_repeat mismatch) -- treated as missing "
            f"(superseded search?)")

    # ---- stats ----
    n_resolved = len(items) - n_unresolved
    log(f"[stats] tag={args.tag} items={len(items)} resolved={n_resolved} "
        f"unresolved={n_unresolved} kept={len(samples)} "
        f"dropped_zero_valid={n_dropped}")
    if kept_valid_counts:
        mean_v = sum(kept_valid_counts) / len(kept_valid_counts)
        log(f"[stats] valid paths/item (kept): mean={mean_v:.2f} "
            f"min={min(kept_valid_counts)} max={max(kept_valid_counts)}; "
            f"identity valid on {n_id_valid}/{len(samples)} kept items")
        kc = sorted(kept_by_subj.values())
        log(f"[stats] kept/subject over {len(kept_by_subj)}/{len(subjects)} "
            f"subjects: min={kc[0]} med={kc[len(kc) // 2]} max={kc[-1]}")
    if args.identity_ev_dir and (id_cross_agree or id_cross_mismatch):
        log(f"[stats] identity cross-check top-10 ev vs identity_ev_dir: "
            f"{id_cross_agree} agree, {id_cross_mismatch} mismatch")

    # ---- corpus (only when every item is fully resolved) ----
    if n_unresolved:
        log(f"[status] NEEDS_PASSES -- corpus NOT written "
            f"({n_unresolved} items unresolved; run the needed gold_evidence "
            f"passes, then re-run this converter)")
        return 0

    if not args.no_shuffle:
        random.Random(args.seed).shuffle(samples)
    out_dir = os.path.join(args.out_root, args.model_path.strip("/"),
                           "dart-math-diff-1")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "merged_mcts_samples.json")
    json.dump({
        "samples": samples,
        "meta": {
            "builder": "scripts/baselines/fewshot/polar_fs_data.py",
            "tag": args.tag, "model_path": args.model_path,
            "depth": args.depth, "search_dir": os.path.abspath(args.search_dir),
            "ev_root": os.path.abspath(args.ev_root),
            "fit_file": os.path.abspath(args.fit_file),
            "supervision": "greedy_match",
            "shuffle_seed": None if args.no_shuffle else args.seed,
            "n_items": len(items), "n_kept": len(samples),
            "n_dropped_zero_valid": n_dropped,
        },
    }, open(out_path, "w"))
    log(f"[out] {len(samples)} samples -> {out_path}")
    log(f"[out] train with: run_polar.py --model_path {args.model_path} "
        f"--data_root {args.out_root} --target_diff 1")
    log("[status] COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
