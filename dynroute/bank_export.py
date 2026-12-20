"""Build dynroute/bank/ from the raw experiment outputs (run once, on llmc-gpu-2).

Each banked arm keeps only the fields the tables read (one gzipped JSON line per row); each banked search keeps
the stored top-10 programs per subject. SOURCES below is also the provenance record: where every banked
item was originally written. Copies from other hosts were made byte-identical (md5-checked) beforehand:
  SW  = session archive of the 7-model logs (copies of alfa / llmc-gpu-1 / llmc-gpu-2 arm directories)
  T7  = copies of the mdx baseline arms (mdx:~/polar_out)
  ALFA = copies of alfa:/home/xstefan3/PP/out (Qwen3 bagged members)
  OUT = llmc-gpu-2:/data/llmc-michal/PP2/out (everything run there)

    python -m dynroute.bank_export /path/to/dynroute/bank
"""
import glob
import gzip
import json
import os
import sys

V = "/data/llmc-michal/PP2/paper_verify"
SW, T7, ALFA, OUT = f"{V}/t156/arch/tmp/switchlogs", f"{V}/t7/mdx_copy", f"{V}/bank_src/alfa", "/data/llmc-michal/PP2/out"
KEEP = ("id", "answer", "gt", "correct", "ans_conf", "p_gold", "mindskip_capacity", "cand_rank")
LADDER_ARMS = ["direct"] + [f"cand_k{k}" for k in range(10)]


def sources():
    """{banked name: raw output directory it is exported from} (also saved as bank/SOURCES.json)."""
    s = {}
    seven = {  # model: (dir in SW, arm names)
        # DeepSeek: Direct, CoT, Program, its search, the 10 candidate arms, 15 bagged members and their evidence
        "ds": ["ds7b_mmlu_direct_c", "ds_mmlu_cot10k_c", "ds_mmlu_ppsearch_c", "mcts_ds"]
              + [f"ds_cand_k{k}" for k in range(10)] + [f"{p}_ds_m{m}" for p in ("bagarm", "oobev") for m in range(15)],
        "q3": ["q3_mmlu_direct_c", "q3_mmlu_cot10k_c", "q3_mmlu_ppsearch_c", "mcts_q3"] + [f"q3_cand_k{k}" for k in range(10)],
        "lm8": ["lm8_mmlu_direct", "lm8_mmlu_cot10k", "lm8_mcts", "lm8_mmlu_idev"] + [f"lm8_cand_k{k}" for k in range(10)],
        "min3": ["min3_direct_sys", "min3_mmlu_cot10k", "min3_mcts"] + [f"min3_cand_k{k}" for k in range(10)],
        "q35": ["q35_mmlu_direct", "q35_mmlu_cot10k", "q35_mmlu_ppsearch2", "mmlu_mcts_q35", "q35_mmlu_idev"]
               + [f"q35_mmlu_cand_k{k}" for k in range(10)],
        "gm26": ["gm26_mmlu_direct", "gm26_mmlu_cot10k", "gm26_cand_k0", "gm26_mmlu_idev"],
        "gm31": ["gm31_mmlu_direct", "gm31_mmlu_cot10k", "gm31_mcts", "gm31_mmlu_idev"] + [f"gm31_cand_k{k}" for k in range(10)],
    }
    for m, names in seven.items():
        s.update({n: f"{SW}/{m}/{n}" for n in names})
    s.update({n: f"{ALFA}/{n}" for n in (f"{p}_q3_m{m}" for p in ("bagarm", "oobev") for m in range(15))})
    s.update({n: f"{OUT}/{n}" for n in ["gm26_mcts", "gm26_cand_k1", "min3_mcts_redo"]})
    # Table 7: trained baselines
    s.update({f"mskarm_{m}": f"{T7}/mskarm_{m}" for m in ("ds", "lm8", "min3", "q3", "q35")})
    s.update({f"mskarm_{m}": f"{OUT}/mskarm_{m}" for m in ("gm26", "gm31")})
    s.update({f"polararm_{m}": f"{T7}/polararm_{m}" for m in ("ds", "lm8")})
    for m in ("ds", "lm8", "min3", "q3", "q35", "gm26", "gm31"):
        s.update({f"fs_{a}_{m}": f"{OUT}/fs/{a}_{m}" for a in ("mskarm", "drllmarm", "polararm")})
    # Tables 8/9 and the Apertus rungs: trajectory ladders
    rungs = [f"ol_{r}" for r in ("s05", "s15", "s1a", "s1b", "s1c", "base", "sft", "dpo", "rlvr")] \
        + [f"smollm3_{r}" for r in ("s05", "s15", "s25", "s50", "s100", "base", "sft", "apo", "final")] \
        + [f"apertus_{r}" for r in ("s05", "s15", "s25", "s50", "s100", "base", "sft", "final")]
    for t in rungs:
        s[f"{t}_mcts"] = f"{OUT}/{t}_mcts"
        for a in LADDER_ARMS:
            s[f"{t}_{a}"] = f"{OUT}/{t}_{a}"
            if os.path.isdir(f"{OUT}/{t}_{a}_r2"):              # second sampling draw (Transferable Oracle)
                s[f"{t}_{a}_r2"] = f"{OUT}/{t}_{a}_r2"
    for t in ("ol_s1a", "ol_s1b", "ol_s1c", "ol_base", "ol_sft", "ol_dpo", "ol_rlvr"):   # OLMo rungs with bagging
        s.update({f"{p}_{t}_m{m}": f"{OUT}/{p}_{t}_m{m}" for p in ("bagarm", "oobev") for m in range(15)})
    return s


def export(name, src, dst):
    """Export raw directory `src` as bank item `name` into `dst`; returns the number of rows/subjects (0: nothing).
    An arm is a directory of results.shard*.jsonl files; a search is a directory of <subject>.json files."""
    if glob.glob(f"{src}/results.shard*.jsonl"):
        rows = {}
        for f in sorted(glob.glob(f"{src}/results.shard*.jsonl")):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    # keyed by (query, candidate rank): a later row of the same query replaces the earlier one
                    # (resumed runs); PoLar arms keep all five ranked candidates of a query
                    rows[(r["id"], r.get("cand_rank"))] = {k: r[k] for k in KEEP if k in r}
        with gzip.open(f"{dst}/{name}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
        return len(rows)
    files = glob.glob(f"{src}/*.json")
    if files:
        out = {}
        for fn in files:
            j = json.load(open(fn))
            # per subject: the standard pass's reward and the top-10 programs with their fitness
            out[j["task"]] = {"full_reward": j.get("full_reward"),
                              "top": [{k: t[k] for k in ("path", "reward", "n_repeat", "p_gold_items") if k in t} for t in j["top"]]}
        with gzip.open(f"{dst}/{name}.json.gz", "wt") as f:
            json.dump(out, f)
        return len(out)
    return 0


if __name__ == "__main__":
    dst = sys.argv[1]
    os.makedirs(dst, exist_ok=True)
    srcs = sources()
    json.dump(srcs, open(f"{dst}/SOURCES.json", "w"), indent=0)
    for name, src in srcs.items():
        n = export(name, src, dst)
        print(f"{name:32s} {n:6d}  <- {src}" if n else f"{name:32s} MISSING  <- {src}", flush=True)
