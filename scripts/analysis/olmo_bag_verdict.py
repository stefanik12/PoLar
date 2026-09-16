"""EXACT port of strategies.py vote5/vote15/softVote15 for the Olmo ladder rungs.

vote()/oobw/qn/ok are copied verbatim from the DS-era strategies.py; only the
directory names are parameterized and the CoT-dependent strategies (taskSwitch,
confSwitch-over-bagged) are omitted -- pretraining rungs have no CoT arm.
Weights: oobw[s][m] = mean p_gold of member m's route on its HELD pair (from
oobev_{T}_m{m}); soft vote multiplies by the member's per-query ans_conf.
"""
import json, glob, os, sys
from collections import defaultdict

O = os.environ.get("OLMO_OUT") or "/data/llmc-michal/PP2/out"
PAIRS = [(0,1),(2,3),(4,5),(6,7),(8,9),(0,2),(1,4),(3,6),(5,8),(7,9),(0,3),(1,5),(2,7),(4,9),(6,8)]
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def rows(d):
    out = {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); out[r["id"]] = r
    return out
def ok(r): return bool(r.get("correct") or (qn(r.get("answer")) == qn(r.get("gt")) and qn(r.get("gt"))))

def analyze(T):
    direct = rows(f"{T}_direct")
    search = rows(f"{T}_cand_k0")
    members = [rows(f"bagarm_{T}_m{m}") for m in range(15)]
    oobw = defaultdict(dict)
    for m in range(15):
        ev = rows(f"oobev_{T}_m{m}")
        per = defaultdict(list)
        for i, r in ev.items():
            s = i.split("-fit")[0]; di = int(i.split("-fit")[1].split("-")[0])
            if di in PAIRS[m]: per[s].append(r["p_gold"])
        for s, v in per.items(): oobw[s][m] = sum(v)/len(v)
    subjects = sorted({i.split("-test")[0] for i in direct})
    qids = sorted(direct)
    def vote(i, K, soft):
        s = i.split("-test")[0]
        votes = defaultdict(float); rep = {}
        for m in range(K):
            r = members[m].get(i)
            if r is None: continue
            a = qn(r.get("answer"))
            if not a: continue
            w = oobw[s].get(m, 0.0)
            if soft: w *= (r.get("ans_conf") or 0.0)
            votes[a] += w
            if a not in rep or (r.get("ans_conf") or 0) > (rep[a].get("ans_conf") or 0): rep[a] = r
        if not votes: return None, None
        best = max(votes, key=votes.get)
        return best, rep[best]
    per = {k: defaultdict(lambda: [0, 0]) for k in
           ("direct", "ppSearchArg", "vote5", "vote15", "softVote15")}
    for i in qids:
        s = i.split("-test")[0]; gt = qn(direct[i].get("gt"))
        aD, aS = direct.get(i), search.get(i)
        v5, _ = vote(i, 5, False); v15, _ = vote(i, 15, False); sv15, _ = vote(i, 15, True)
        arms = {"direct": (qn(aD.get("answer")) if aD else None),
                "ppSearchArg": (qn(aS.get("answer")) if aS else None),
                "vote5": v5, "vote15": v15, "softVote15": sv15}
        for k in per:
            a = arms[k]
            per[k][s][1] += 1; per[k][s][0] += bool(a and a == gt)
    print(f"=== {T} ({len(subjects)} subjects) ===")
    for k in per:
        m = sum(v[0]/v[1] for v in per[k].values())/len(per[k])
        print(f"  {k:12s} {m:.3f}")
    return per

for T in (sys.argv[1:] or ["ol_s1a", "ol_base", "ol_rlvr", "ol_s1b", "ol_s1c", "ol_sft", "ol_dpo"]):
    if glob.glob(f"{O}/bagarm_{T}_m14/results.shard*.jsonl"):
        analyze(T)
    else:
        print(f"=== {T}: bagged arms not complete, skipped ===")
