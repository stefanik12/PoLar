"""Check: dynroute.arc rebuilds the textual ARC-AGI-1 beds byte for byte, and every stored gold option is the
real ARC test output. Needs the public ARC-AGI-1 tasks: a local checkout's data/ dir in ARC_AGI_DIR, else the
repository tarball is downloaded (~300 KB, kept in memory). CPU only.

    python -m dynroute.checks.check_arc_bed      (from the repository root)
Compares with the banked beds (arc_bed_train / arc_bed_eval / arc_bed_fit_eval = data/arc1-train-mc.jsonl,
data/arc1-eval-mc.jsonl, data/arc1-fitdemos-eval.jsonl) and, if present, data/arc1-eval-mc-t.jsonl.gz (the
tight-distractor bed of the Qwen3-8B run).
"""
import gzip
import hashlib
import json
import os
import re

from dynroute import arc
from dynroute.bank import BANK


def md5(recs):
    """md5 of the records written as a .jsonl file (one json.dumps line each)."""
    return hashlib.md5("".join(json.dumps(r) + "\n" for r in recs).encode()).hexdigest()


def stored(path):
    """md5 of a gzipped file's decompressed content; None if the file does not exist."""
    return hashlib.md5(gzip.open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


if __name__ == "__main__":
    train, ev = arc.fetch_tasks("training"), arc.fetch_tasks("evaluation")
    built = {"arc_bed_train": arc.bed("training", train), "arc_bed_eval": arc.bed("evaluation", ev)}
    # fit items only for the evaluation tasks that passed the bed's filters
    built["arc_bed_fit_eval"] = arc.fit_items(ev, {r["task_id"] for r in built["arc_bed_eval"]})
    files = {k: f"{BANK}/{k}.jsonl.gz" for k in built}
    # the tight bed is not banked: compared only if data/arc1-eval-mc-t.jsonl.gz exists (path from the cwd)
    built["arc1-eval-mc-t"], files["arc1-eval-mc-t"] = arc.bed("evaluation", ev, tight=True), "data/arc1-eval-mc-t.jsonl.gz"
    bad = 0                                         # number of stored files that differ (missing ones do not count)
    for k, recs in built.items():
        s = stored(files[k])
        same = s == md5(recs)
        bad += s is not None and not same
        print(f"{k:18s} {len(recs):4d} records  rebuilt md5 {md5(recs)[:12]}  stored {str(s)[:12]}  "
              f"{'IDENTICAL' if same else 'not found' if s is None else 'DIFFERENT'}")
    # item id -> str() of the task's real test output, the form the options are printed in
    gold = {f"arc1{'t' if s == 'training' else 'e'}-{tid}": str(t["test"][0]["output"])
            for s, ts in (("training", train), ("evaluation", ev)) for tid, t in ts}
    n = ok = 0
    for r in built["arc_bed_train"] + built["arc_bed_eval"]:
        for v in r["variants"] + r["verify_variants"]:          # selection and held-out orderings
            opts = dict(re.findall(r"^([A-D])\. (\[\[.*\]\])$", v["question"], re.M))   # letter -> grid string
            # ok: the answer letter's grid is the real output, and no other option repeats it
            n, ok = n + 1, ok + (opts[v["answer"]] == gold[r["id"]] and list(opts.values()).count(gold[r["id"]]) == 1)
    print(f"gold option == ARC test output (and unique) on {ok}/{n} orderings (paper: 1317/1317 selection orderings)")
    print("ALL BEDS IDENTICAL" if bad == 0 and ok == n else "MISMATCH")
