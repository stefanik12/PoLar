"""How the t3_* / t4_* bank files were derived from the raw outputs, and a check that they still match.

    DYNROUTE_RAW=<dir> python -m dynroute.checks.check_analysis_bank          compare with dynroute/bank
    DYNROUTE_RAW=<dir> WRITE=<outdir> python -m dynroute.checks.check_analysis_bank   (re)write them

<dir> mirrors the hosts' file names (a copy lives at llmc-gpu-2:/data/llmc-michal/PP2/paper_verify/t34/raw):
  from mdx:~/polar_out  mcts_gsm8k_train_direct/.../merged_mcts_samples.shard*.json   GSM8K-train search (v5)
                        mcts_gsm8k_direct/.../merged_mcts_samples.json                 GSM8K-test search (job 4517 = gsm0-99)
                        mcts_arc_mc/.../merged_mcts_samples.json, arc_verify.shard*.json  ARC search + held-out verification
                        loops_gsm8k/results.shard*.jsonl, routes_loop.json (from ~/PoLar)  fixed-cycle scan (job 4479)
                        feature_analysis.json, feature_pu.json                         validity-scorer outputs (GPU runs)
                        ood_stats_cosdot.json, ds_matched_pairs.json, ds_finals.npz   Table 4 (also in reports/gsm/ood_matched)
  from llmc-gpu-1:/data/llmc-michal/out  b3_mmlu_search_{raw,centered,graded_raw}.json  MMLU decision-point searches
"""
import glob
import gzip
import json
import os
import shutil

RAW = os.environ["DYNROUTE_RAW"]
BANK = os.environ.get("DYNROUTE_BANK", os.path.join(os.path.dirname(__file__), "..", "bank"))
DS = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/dart-math-diff-1"
FULL = list(range(28))


def samples(pattern):
    out = {}
    for f in sorted(glob.glob(f"{RAW}/{pattern}")):
        for s in json.load(open(f))["samples"]:
            out.setdefault(str(s["id"]), s)
    return out


def gsm8k_search():
    """Per problem: standard pass correct (initial_score >= 1) and number of valid transitions (train);
    the valid non-standard programs of the first 100 test problems (the job-4517 run)."""
    tr = samples(f"mcts_gsm8k_train_direct/{DS}/merged_mcts_samples.shard*.json")
    te = samples(f"mcts_gsm8k_direct/{DS}/merged_mcts_samples.json")
    return {"train": [[i, s.get("initial_score", 0) >= 1, len(s.get("final_valid_transitions", []))] for i, s in tr.items()],
            "test100": [[i, te[i].get("initial_score", 0) >= 1,
                         [p for p in te[i].get("final_valid_transitions", []) if p != FULL]]
                        for i in (f"gsm{k}" for k in range(100))]}


def arc_programs():
    """ARC-AGI-1 (262 training tasks): programs valid on the search's orderings AND on the 3 held-out
    orderings. repairs = on tasks the standard pass misses, preserving = on tasks it solves;
    rejected = the search-rejected non-standard programs with a repeat, on the repair tasks."""
    surv = {}
    for f in sorted(glob.glob(f"{RAW}/arc_verify.shard*.json")):
        for r in json.load(open(f))["rows"]:
            if r["group"] == "discovered":
                surv[(r["id"], tuple(r["path"]))] = bool(r["survived"])
    out = {"repairs": {}, "preserving": {}, "rejected": {}}
    for pid, s in samples(f"mcts_arc_mc/{DS}/merged_mcts_samples.json").items():
        got = [p for p in s.get("final_valid_transitions", []) if p != FULL and surv.get((pid, tuple(p)))]
        if not got:
            continue
        if s.get("initial_score", 0) >= 1:
            out["preserving"][pid] = got
        else:
            out["repairs"][pid] = got
            out["rejected"][pid] = [p for p in s.get("final_invalid_transitions", [])
                                    if p != FULL and len(set(p)) < len(p)]
    return out


def loop_scan():
    """Per route of routes_loop.json: its definition and correct answers over the 150 GSM8K test problems."""
    acc = {}
    for f in glob.glob(f"{RAW}/loops_gsm8k/results.shard*.jsonl"):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if r.get("route_id") is not None:
                    a = acc.setdefault(r["route_id"], [0, 0])
                    a[0] += int(r["correct"]); a[1] += 1
    return [dict(id=m["id"], type=m["type"], count=m.get("count"), seg=m.get("seg"), start=m.get("start"),
                 n_correct=acc[m["id"]][0], n=acc[m["id"]][1])
            for m in json.load(open(f"{RAW}/routes_loop.json")) if m["id"] in acc]


def validity_scorer():
    """Stored outputs of the two GPU runs (feature matrices were extracted on the fly)."""
    pu = json.load(open(f"{RAW}/feature_pu.json"))
    return {"feature_analysis": json.load(open(f"{RAW}/feature_analysis.json")),
            "feature_pu": {k: {"best": v["best"], "final": v["final"]} for k, v in pu.items()}}


def mmlu_search():
    keep = ("id", "direction", "b0", "offset", "perm_offsets", "S1", "S1_perm", "cot_correct", "hit_cap")
    return {name: [{k: r[k] for k in keep} for r in json.load(open(f"{RAW}/b3_mmlu_search_{name}.json"))["rows"]]
            for name in ("raw", "centered", "graded_raw")}


def flip_ood():
    keep = ("direction", "pid", "b1", "maha_loop", "maha_base", "cos_mean_loop", "cos_mean_base")
    return [{k: r[k] for k in keep} for r in json.load(open(f"{RAW}/ood_stats_cosdot.json"))["rows"]]


def ds_pairs():
    keep = ("pid", "exec_len", "rep", "correct_path", "wrong_path")
    return [{k: p[k] for k in keep} for p in json.load(open(f"{RAW}/ds_matched_pairs.json"))["pairs"]]


FILES = {"t3_gsm8k_search": gsm8k_search, "t3_arc_programs": arc_programs, "t3_loop_scan": loop_scan,
         "t3_validity_scorer": validity_scorer, "t3_mmlu_search": mmlu_search,
         "t4_flip_ood": flip_ood, "t4_pairs": ds_pairs}

if __name__ == "__main__":
    out = os.environ.get("WRITE")
    for name, derive in FILES.items():
        obj = json.loads(json.dumps(derive()))
        if out:
            json.dump(obj, gzip.open(f"{out}/{name}.json.gz", "wt"))
            print("wrote", name)
        else:
            assert obj == json.load(gzip.open(f"{BANK}/{name}.json.gz", "rt")), name
            print("PASS", name)
    if out:
        shutil.copy(f"{RAW}/ds_finals.npz", f"{out}/t4_finals.npz")       # the 419 pairs' final states, as dumped
    else:
        assert open(f"{RAW}/ds_finals.npz", "rb").read() == open(f"{BANK}/t4_finals.npz", "rb").read()
        print("PASS t4_finals")
