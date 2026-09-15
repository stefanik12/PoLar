"""softVote10 + cvPP (LOO-cross-validated candidate selection) from banked logs.

cvPP: per subject, 10 leave-one-demo-out folds over each candidate's p_gold_items;
each fold picks argmax_k of the mean over the 9 kept items; the subject's route is
the majority pick (ties -> higher full mean). Tests whether selection STABILITY
beats raw argmax (k0). Uses only fit-side evidence -> deployable.
"""
import json, glob, os, sys
from collections import defaultdict, Counter

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = {
    "ds":   ("ds/mcts_ds",     "ds/ds_cand_k{k}",       28),
    "q3":   ("q3/mcts_q3",     "q3/q3_cand_k{k}",       36),
    "min3": ("min3/min3_mcts", "min3/min3_cand_k{k}",   34),
    "q35":  ("q35/mmlu_mcts_q35","q35/q35_mmlu_cand_k{k}", 32),
    "lm8":  ("lm8/lm8_mcts",   "lm8/lm8_cand_k{k}",     32),
    "gm31": ("gm31/gm31_mcts", "gm31/gm31_cand_k{k}",   60),
}
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def ok(r): return bool(r and (r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt")))))
def rows(d):
    out = {}
    for f in glob.glob(os.path.join(BASE, d, "results.shard*.jsonl")):
        for l in open(f):
            r = json.loads(l); out[r["id"]] = r
    return out
def macro(per): return sum(v[0] / v[1] for v in per.values()) / len(per)

for model, (mdir, kpat, D) in CFG.items():
    files = sorted(glob.glob(os.path.join(BASE, mdir, "*.json")))
    if not files:
        print(f"{model}: no mcts jsons, skipped"); continue
    search = {}
    for f in files:
        j = json.load(open(f)); search[j["task"]] = j
    cands = {k: rows(kpat.format(k=k)) for k in range(10)}
    if not cands[0]:
        print(f"{model}: no cand arms yet, skipped"); continue
    qids = sorted(cands[0])
    cov = {k: len(cands[k]) for k in range(10)}
    per_sv, per_cv, picks = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), Counter()
    cvsel = {}
    for s, j in search.items():
        tops = j["top"][:10]
        votes = Counter()
        for i in range(10):
            def loo_mean(t):
                pg = t.get("p_gold_items") or [t["reward"]]
                kept = [x for xi, x in enumerate(pg) if xi != i] or pg
                return sum(kept) / len(kept)
            votes[max(range(len(tops)), key=lambda k: loo_mean(tops[k]))] += 1
        best = max(votes, key=lambda k: (votes[k], sum(tops[k].get("p_gold_items") or [tops[k]["reward"]])))
        cvsel[s] = best; picks[best] += 1
    for i in qids:
        s = i.split("-test")[0]; j = search.get(s)
        if j is None: continue
        vv = defaultdict(float)
        for k in range(10):
            r = cands[k].get(i)
            if r is None or k >= len(j["top"]): continue
            a = qn(r.get("answer"))
            if not a: continue
            pg = j["top"][k].get("p_gold_items") or [j["top"][k]["reward"]]
            vv[a] += (sum(pg) / len(pg)) * (r.get("ans_conf") or 1.0)
        per_sv[s][1] += 1
        per_sv[s][0] += bool(vv) and max(vv, key=vv.get) == qn(cands[0][i].get("gt"))
        rc = cands[cvsel[s]].get(i)
        per_cv[s][1] += 1; per_cv[s][0] += ok(rc)
    short = {k: v for k, v in cov.items() if v < len(qids)}
    print(f"{model}: softVote10 {macro(per_sv):.4f} | cvPP {macro(per_cv):.4f} | "
          f"cv picks {dict(picks)} | partial arms {short if short else 'none'}")
