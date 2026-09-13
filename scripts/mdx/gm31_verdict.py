"""gm31 MMLU verdict: direct / CoT / fitted PP / soft vote / confSwitch (port of min3_verdict)."""
import json, glob, os
from collections import defaultdict
O = os.environ.get("GM31_OUT") or os.path.expanduser("~/polar_out")
DEPTH = 60
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def rows(d):
    out = {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            out[r["id"]] = r
    return out
def ok(r): return bool(r and (r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt")))))
def macro(per): return sum(v[0]/v[1] for v in per.values())/len(per) if per else float("nan")

direct = rows("gm31_mmlu_direct")
cot    = rows("gm31_mmlu_cot10k")
cands  = {k: rows(f"gm31_cand_k{k}") for k in range(10)}
search = {}
for f in glob.glob(f"{O}/gm31_mcts/*.json"):
    j = json.load(open(f)); search[j["task"]] = j

qids = sorted(set(direct) & set(cot)) if cot else sorted(direct)
print(f"matched queries: {len(qids)}")
print("rows:", f"direct {len(direct)}, cot {len(cot)},",
      ", ".join(f"k{k} {len(cands[k])}" for k in range(10)))
_short = [k for k in range(10) if cands[k] and sum(1 for i in qids if i in cands[k]) < len(qids)]
if _short:
    print(f"WARNING: PARTIAL candidate arms {_short} -- missing rows score as WRONG; "
          f"PP/softVote/confSwitch numbers below are NOT final")

def score(getter):
    per = defaultdict(lambda: [0, 0])
    for i in qids:
        s = i.split("-test")[0]
        per[s][1] += 1; per[s][0] += bool(getter(i, s))
    return macro(per)

res = {}
res["direct"] = score(lambda i, s: ok(direct.get(i)))
if cot: res["cot10k"] = score(lambda i, s: ok(cot.get(i)))
if cands[0]:
    res["ppFitted(argmax)"] = score(lambda i, s: ok(cands[0].get(i)))
    def softvote(i, s):
        j = search.get(s)
        if j is None: return False
        votes = defaultdict(float)
        for k in range(10):
            r = cands[k].get(i)
            if r is None or k >= len(j["top"]): continue
            a = qn(r.get("answer"))
            if not a: continue
            pg = j["top"][k].get("p_gold_items") or [j["top"][k]["reward"]]
            votes[a] += (sum(pg)/len(pg)) * (r.get("ans_conf") or 1.0)
        if not votes: return False
        return max(votes, key=votes.get) == qn(cands[0][i].get("gt"))
    res["softVote10"] = score(softvote)
def confswitch(i, s):
    # deployable tie policy: CoT wins confidence ties (max((conf,ok)) would leak
    # the label -- it prefers the correct arm on exact ties)
    labeled = [("cot", cot.get(i)), ("direct", direct.get(i)),
               ("pp", cands[0].get(i) if cands[0] else None)]
    arms = [(r.get("ans_conf") or 0, prio, ok(r))
            for prio, (name, r) in enumerate([x for x in labeled if x[1]][::-1])]
    return max(arms)[2] if arms else False
res["confSwitch"] = score(confswitch)
for k, v in res.items():
    print(f"  {k:20s} {v:.3f}")
if search:
    n_id = sum(1 for j in search.values() if tuple(j["top"][0]["path"]) == tuple(range(DEPTH)))
    print(f"search: identity-best on {n_id}/{len(search)} subjects")
