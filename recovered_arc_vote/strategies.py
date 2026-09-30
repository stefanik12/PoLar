"""All-strategy MMLU analysis: direct / vanillaCoT / ppSearchArg / vote5 / vote15 /
softVote (OOB x ans_conf) / taskSwitch (demo-gated, #3) / confSwitch. Per model.
Dumps per-subject CSV for further experimentation."""
import json, glob, sys, csv
from collections import defaultdict
O = "/home/xstefan3/PP/out"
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

def analyze(tag, dirarm, cotarm, searcharm):
    direct, cot, search = rows(dirarm), rows(cotarm), rows(searcharm)
    members = [rows(f"bagarm_{tag}_m{m}") for m in range(15)]
    # OOB weights from held-pair evidence
    oobw = defaultdict(dict)   # subj -> m -> w
    for m in range(15):
        ev = rows(f"oobev_{tag}_m{m}")
        per = defaultdict(list)
        for i, r in ev.items():
            s = i.split("-fit")[0]; di = int(i.split("-fit")[1].split("-")[0])
            if di in PAIRS[m]: per[s].append(r["p_gold"])
        for s, v in per.items(): oobw[s][m] = sum(v)/len(v)
    # gate signals
    id_ev = defaultdict(list)
    for i, r in rows(f"oobev_{tag}_id").items():
        id_ev[i.split("-fit")[0]].append(r["p_gold"])
    gate_direct = {s: sum(v)/len(v) for s, v in id_ev.items()}
    cd = rows(f"{tag}_mmlu_cotdemo_c")
    cda = defaultdict(list)
    for i, r in cd.items(): cda[i.split("-fit")[0]].append(ok(r))
    gate_cot = {s: sum(v)/len(v) for s, v in cda.items()}
    gate_pp = {s: max(w.values()) for s, w in oobw.items() if w}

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
           ("direct","vanillaCoT","ppSearchArg","vote5","vote15","softVote15","taskSwitch","confSwitch")}
    for i in qids:
        s = i.split("-test")[0]; gt = qn(direct[i].get("gt"))
        aD, aC, aS = direct.get(i), cot.get(i), search.get(i)
        v5, _ = vote(i, 5, False); v15, rep15 = vote(i, 15, False); sv15, _ = vote(i, 15, True)
        arms = {"direct": (qn(aD.get("answer")) if aD else None),
                "vanillaCoT": (qn(aC.get("answer")) if aC else None),
                "ppSearchArg": (qn(aS.get("answer")) if aS else None),
                "vote5": v5, "vote15": v15, "softVote15": sv15}
        for k in ("direct","vanillaCoT","ppSearchArg","vote5","vote15","softVote15"):
            a = arms[k]
            per[k][s][1] += 1; per[k][s][0] += bool(a and a == gt)
        g = {"direct": gate_direct.get(s, 0), "vanillaCoT": gate_cot.get(s, 0), "vote15": gate_pp.get(s, 0)}
        pick = max(g, key=g.get)
        a = arms[pick]
        per["taskSwitch"][s][1] += 1; per["taskSwitch"][s][0] += bool(a and a == gt)
        cands = []
        if aD and aD.get("ans_conf") is not None: cands.append((aD["ans_conf"], qn(aD.get("answer"))))
        if aC and aC.get("ans_conf") is not None: cands.append((aC["ans_conf"], qn(aC.get("answer"))))
        if v15 and rep15 is not None and rep15.get("ans_conf") is not None: cands.append((rep15["ans_conf"], v15))
        a = max(cands)[1] if cands else None
        per["confSwitch"][s][1] += 1; per["confSwitch"][s][0] += bool(a and a == gt)
    print(f"\n=== {tag} ({len(subjects)} subjects) ===")
    for k in per:
        m = sum(v[0]/v[1] for v in per[k].values())/len(per[k])
        print(f"  {k:12s} {m:.3f}")
    with open(f"{O}/strategies_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["subject"] + list(per))
        for s in subjects:
            w.writerow([s] + [round(per[k][s][0]/per[k][s][1], 3) for k in per])
    return per

analyze("ds", "ds7b_mmlu_direct_c", "ds_mmlu_cot10k_c", "ds_mmlu_ppsearch_c")
analyze("q3", "q3_mmlu_direct_c", "q3_mmlu_cot10k_c", "q3_mmlu_ppsearch_c")
