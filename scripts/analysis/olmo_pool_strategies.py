"""All routing-inference strategies computable from the BANKED ladder outputs.

Per rung: direct, ppFitted(k0), softVote10, cvPP, pool-restricted 15-member
vote/softVote (build_maps15.py member selection over the top-10 candidate pool
+ the validated strategies.py vote()), 2-arm confSwitch and cross-fitted margin
rule (direct<->pp), and oracles (per-query best of {direct,k0..k9}).
No new inference: candidates' test rows come from cand_k0-9, member selection
from ev_k0-9, weights from held-pair p_gold (PAIRS as in the original)."""
import json, glob, os, sys
from collections import defaultdict

O = os.environ.get("OLMO_OUT") or "/data/llmc-michal/PP2/out"
PAIRS = [(0,1),(2,3),(4,5),(6,7),(8,9),(0,2),(1,4),(3,6),(5,8),(7,9),(0,3),(1,5),(2,7),(4,9),(6,8)]
TAUS = [0, .001, .002, .005, .01, .02, .05, .1, .2, .5]
def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def rows(d):
    out = {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); out[r["id"]] = r
    return out
def ok(r): return bool(r and (r.get("correct") or (qn(r.get("answer")) == qn(r.get("gt")) and qn(r.get("gt")))))

def analyze(T):
    direct = rows(f"{T}_direct")
    cands = {k: rows(f"{T}_cand_k{k}") for k in range(10)}
    search = {}
    for f in glob.glob(f"{O}/{T}_mcts/*.json"):
        j = json.load(open(f)); search[j["task"]] = j
    # evidence matrix: E[pid][k][demo_idx] = p_gold
    E = defaultdict(lambda: defaultdict(dict))
    for k in range(10):
        for i, r in rows(f"{T}_ev_k{k}").items():
            pid = i.split("-fit")[0]; di = int(i.split("-fit")[1].split("-")[0])
            E[pid][k][di] = r["p_gold"]
    # build_maps15 member selection over the candidate pool
    msel, oobw = defaultdict(dict), defaultdict(dict)   # subj -> m -> k / weight
    for m, held in enumerate(PAIRS):
        train = [i for i in range(10) if i not in held]
        for pid, ks in E.items():
            best, bv = None, -1
            for k, d in ks.items():
                vals = [d[i] for i in train if i in d]
                if not vals: continue
                v = sum(vals)/len(vals)
                if v > bv: best, bv = k, v
            if best is None: continue
            msel[pid][m] = best
            vals = [E[pid][best][i] for i in held if i in E[pid][best]]
            oobw[pid][m] = sum(vals)/len(vals) if vals else 0.0
    qids = sorted(direct)
    subs = sorted({i.split("-test")[0] for i in qids})
    folds = {s: k % 5 for k, s in enumerate(subs)}
    def poolvote(i, K, soft):     # strategies.py vote(), members = selected candidates
        s = i.split("-test")[0]
        votes = defaultdict(float)
        for m in range(K):
            k = msel[s].get(m)
            if k is None: continue
            r = cands[k].get(i)
            if r is None: continue
            a = qn(r.get("answer"))
            if not a: continue
            w = oobw[s].get(m, 0.0)
            if soft: w *= (r.get("ans_conf") or 0.0)
            votes[a] += w
        return max(votes, key=votes.get) if votes else None
    def sv10(i):
        s = i.split("-test")[0]; j = search.get(s)
        if j is None: return None
        votes = defaultdict(float)
        for k in range(10):
            r = cands[k].get(i)
            if r is None or k >= len(j["top"]): continue
            a = qn(r.get("answer"))
            if not a: continue
            pg = j["top"][k].get("p_gold_items") or [j["top"][k]["reward"]]
            votes[a] += (sum(pg)/len(pg)) * (r.get("ans_conf") or 1.0)
        return max(votes, key=votes.get) if votes else None
    def stat2(i, tau):            # direct-default vs pp margin rule
        rd, rp = direct[i], cands[0].get(i)
        if rp is None: return ok(rd)
        return ok(rp) if (rp.get("ans_conf") or 0) >= (rd.get("ans_conf") or 0) + tau else ok(rd)
    res = {}
    def macro(fn):
        per = defaultdict(lambda: [0, 0])
        for i in qids:
            s = i.split("-test")[0]
            per[s][1] += 1; per[s][0] += bool(fn(i))
        return sum(v[0]/v[1] for v in per.values())/len(per)
    gtq = {i: qn(direct[i].get("gt")) for i in qids}
    res["direct"] = macro(lambda i: ok(direct[i]))
    res["ppFitted(k0)"] = macro(lambda i: ok(cands[0].get(i)))
    res["softVote10"] = macro(lambda i: sv10(i) == gtq[i])
    res["vote15pool"] = macro(lambda i: poolvote(i, 15, False) == gtq[i])
    res["softVote15pool"] = macro(lambda i: poolvote(i, 15, True) == gtq[i])
    res["confSwitch2(dir,pp)"] = macro(lambda i: stat2(i, 0))
    cv = 0
    for F in range(5):
        tr = [i for i in qids if folds[i.split("-test")[0]] != F]
        te = [i for i in qids if folds[i.split("-test")[0]] == F]
        tau = max(TAUS, key=lambda t: (sum(stat2(i, t) for i in tr), t))
        cv += sum(stat2(i, tau) for i in te)
    res["marginCV(dir,pp)"] = cv / len(qids)   # micro over folds; subjects balanced
    res["oracle(dir,k0-9)"] = macro(lambda i: ok(direct[i]) or any(ok(cands[k].get(i)) for k in range(10)))
    return res

table = {}
for T in ["ol_s05", "ol_s15", "ol_s1a", "ol_s1b", "ol_s1c", "ol_base", "ol_sft", "ol_dpo", "ol_rlvr"]:
    if not glob.glob(f"{O}/{T}_cand_k9/results.shard*.jsonl"): 
        print(f"{T}: incomplete, skipped"); continue
    table[T] = analyze(T)
    print(T, {k: round(v, 3) for k, v in table[T].items()})
json.dump(table, open(f"{O}/olmo_pool_strategies.json", "w"))
