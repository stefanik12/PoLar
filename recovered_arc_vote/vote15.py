"""OOB-weighted 15-member vote. argv: model_prefix (q3|gm)"""
import json, glob, sys
from collections import defaultdict
M = sys.argv[1]; O = "/home/xstefan3/PP/out"
def qn(s):
    return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def rows(d):
    out = {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); out[r["id"]] = r
    return out
W = json.load(open(f"/home/xstefan3/PP/PoLar/data/mmlu_{M}_oobw15.json"))
mem = [rows(f"{M}_mmlu_pp15_m{m}") for m in range(15)]
for K in (5, 15):  # vote over first 5 matchings-set members vs all 15
    per = defaultdict(lambda: [0, 0])
    for i in mem[0]:
        s = i.split("-test")[0]
        votes = defaultdict(float)
        for m in range(K):
            row = mem[m].get(i)
            if row is None: continue
            votes[qn(row.get("answer"))] += W.get(s, [1]*15)[m]
        best = max(votes, key=votes.get) if votes else ""
        per[s][1] += 1; per[s][0] += bool(best and best == qn(mem[0][i].get("gt")))
    print(f"{M} vote{K}: {sum(v[0]/v[1] for v in per.values())/len(per):.3f} ({len(per)} subj)")
