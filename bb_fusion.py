"""Fusion analysis for the CoT+PP 15-member run (20 tasks, up to 50 queries each).

Arms per task:
  direct        full route, immediate
  vanillaCoT    full route, CoT-2048
  ppImmVote     OOB-weighted vote of <=15 members, immediate decodes
  ppCotVote     OOB-weighted vote of <=15 members, CoT decodes
  singleCoT     single demo-fitted route under CoT (12 pilot tasks only)
Switching policies:
  taskSwitch    per task: argmax over {vanillaCoT, ppCotVote, ppImmVote, direct} of
                DEMO-side score (vanilla-CoT demo accuracy; members' top OOB weight
                per regime; direct demo evidence)
  confSwitch    per query: among the arms' answers, take the highest ans_conf
Also: quote-normalized alternate scoring (strips quotes before exact match).
"""
import json, glob, sys
from collections import defaultdict

B = "/tmp/bbfinal"
configs = json.load(open(f"{B}/bag_configs.json"))
idx = json.load(open(f"{B}/bag_winner_index.json"))
maps = {r: json.load(open(f"{B}/cotbag_rank{r}.json")) for r in range(15)}
single_pick = json.load(open(f"{B}/cotpp_map.json"))
tasks = sorted(maps[0])

def norm(s): return "".join(str(s or "").split())
def qnorm(s): return norm(s).strip("'" + '"')

def load(dirs):
    seen, out = set(), {}
    for d in dirs:
        for f in glob.glob(f"{B}/{d}/results.shard*.jsonl"):
            for l in open(f):
                if not l.strip(): continue
                r = json.loads(l)
                k = (r["id"], str(r["route_id"]))
                if k in seen: continue
                seen.add(k); out[k] = r
    return out

cot = load(["cotbag_test", "cotbag_test_b", "cotbag_test_c"])
imm = load(["cotbag_test_imm"])
ev = load(["cotbag_ev"])          # CoT-regime demo records (members + full)
ev_imm = load(["cotbag_ev_imm"]) if glob.glob(f"{B}/cotbag_ev_imm/results.shard*.jsonl") else {}
single = load(["bbc_ext_cotpp"])

def oob_weights(evtab):
    w = defaultdict(dict)
    for t in tasks:
        allit = set()
        for k2, cfg in configs.items():
            if k2.startswith(t + "::"): allit |= set(cfg)
        for c in range(15):
            key = f"{t}::c{c}"
            if key not in idx: continue
            rid = idx[key]
            oi = [i for i in sorted(allit - set(configs[key])) if (i, rid) in evtab]
            if oi:
                w[t][rid] = sum(evtab[(i, rid)]["p_gold"] for i in oi) / len(oi)
    return w

w_cot = oob_weights(ev)
w_imm = oob_weights(ev_imm) if ev_imm else w_cot   # fall back to CoT weights

# demo-side scores for the task switch
demo_vanilla = {}   # vanilla-CoT accuracy on the 10 demos
for t in tasks:
    fits = [f"{t}-fit{i}-ord0" for i in range(10)] + [f"{t}-xfit{j}-ord0" for j in range(20)]
    recs = [ev[(i, "full")] for i in fits if (i, "full") in ev]
    demo_vanilla[t] = sum(r["correct"] for r in recs) / len(recs) if recs else 0.0
demo_direct = {}
if ev_imm:
    for t in tasks:
        fits = [i for i in (f"{t}-fit{k}-ord0" for k in range(10)) if (i, "full") in ev_imm]
        demo_direct[t] = (sum(ev_imm[(i, "full")]["p_gold"] for i in fits) / len(fits)) if fits else 0.0

def vote(tab, weights, t, q):
    tally, best = defaultdict(float), {}
    for c in range(15):
        key = f"{t}::c{c}"
        if key not in idx: continue
        rid = idx[key]
        if (q, rid) not in tab: continue
        r = tab[(q, rid)]
        a = norm(r["answer"])
        wgt = max(weights.get(t, {}).get(rid, 0.01), 0.01)
        tally[a] += wgt
        if a not in best or r.get("ans_conf", 0) > best[a].get("ans_conf", 0):
            best[a] = r
    if not tally: return None
    win = max(tally, key=tally.get)
    return best[win]

def acc_of(recs, quotefix=False):
    n = sum(1 for r in recs if r is not None)
    if not n: return None
    if quotefix:
        c = sum(1 for r in recs if r and (r["correct"] or qnorm(r["answer"]) == qnorm(r["gt"])))
    else:
        c = sum(1 for r in recs if r and r["correct"])
    return c / n

rows = []
agg = defaultdict(list)
for t in tasks:
    qids = sorted({i for i, rid in cot if i.startswith(t + "-test") and rid == "full"})
    if not qids: continue
    arms = {}
    arms["direct"] = [imm.get((q, "full")) for q in qids]
    arms["vanillaCoT"] = [cot.get((q, "full")) for q in qids]
    arms["ppImmVote"] = [vote(imm, w_imm, t, q) for q in qids]
    arms["ppCotVote"] = [vote(cot, w_cot, t, q) for q in qids]
    if t in single_pick:
        arms["singleCoT"] = [single.get((q, single_pick[t])) for q in qids]
    # task switch on demo-side scores
    scores = {"vanillaCoT": demo_vanilla.get(t, 0),
              "ppCotVote": max(w_cot.get(t, {}).values() or [0]),
              "ppImmVote": max(w_imm.get(t, {}).values() or [0]),
              "direct": demo_direct.get(t, 0)}
    pick_arm = max(scores, key=scores.get)
    arms["taskSwitch"] = arms[pick_arm]
    # per-query confidence switch among the three main arms
    sw = []
    for j, q in enumerate(qids):
        cands = [arms[a][j] for a in ("vanillaCoT", "ppCotVote", "ppImmVote")
                 if arms[a][j] is not None and arms[a][j].get("ans_conf") is not None]
        sw.append(max(cands, key=lambda r: r["ans_conf"]) if cands else None)
    arms["confSwitch"] = sw
    row = {"task": t, "n": len(qids), "switch_to": pick_arm}
    for a, recs in arms.items():
        row[a] = acc_of(recs)
        row[a + "_q"] = acc_of(recs, quotefix=True)
        if row[a] is not None: agg[a].append(row[a])
        if row[a + "_q"] is not None: agg[a + "_q"].append(row[a + "_q"])
    rows.append(row)

cols = ["direct", "vanillaCoT", "ppImmVote", "ppCotVote", "singleCoT", "taskSwitch", "confSwitch"]
print("| task | n | " + " | ".join(cols) + " | switched to |")
print("|" + "---|" * (len(cols) + 3))
for r in rows:
    cells = " | ".join("—" if r.get(c) is None else f"{r[c]:.3f}" for c in cols)
    print(f"| {r['task']} | {r['n']} | {cells} | {r['switch_to']} |")
means = " | ".join(f"**{sum(agg[c])/len(agg[c]):.3f}**" if agg.get(c) else "—" for c in cols)
print(f"| **mean** | | {means} | |")
print()
meansq = " | ".join(f"{sum(agg[c + '_q'])/len(agg[c + '_q']):.3f}" if agg.get(c + "_q") else "—" for c in cols)
print(f"quote-normalized means: {meansq}")
json.dump(rows, open(f"{B}/fusion_rows.json", "w"))
