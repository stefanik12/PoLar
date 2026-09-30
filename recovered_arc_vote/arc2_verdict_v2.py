"""ARC-2 verdict for one model: baseline / demo-fitted argmax / 15-member vote.
argv: BASE TAG. Selection from search-log evidence only; scoring on held-out orderings."""
import json, glob, sys
from collections import defaultdict
base, tag = sys.argv[1:3]
def rows(d):
    out = {}
    for f in glob.glob(f"{base}/out/{d}/results.shard*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except: continue
            out[(r["id"], str(r["route_id"]))] = r
    return out
baseline = rows(f"arc2_{tag}_base")
fitted = {}
for k in list(range(10)) + ["id"]:
    fitted[k] = rows(f"arc2_{tag}v2_fit_c{k}")
search = {}
for f in glob.glob(f"{base}/out/arc2_mcts_{tag}v2/*.json"):
    j = json.load(open(f)); search[j["task"]] = j
tasks = sorted({i.replace("arc1e-", "").rsplit("-", 0)[0] if False else i for i, _ in baseline})
tasks = sorted({i for i, _ in baseline})
n = len(tasks)
base_acc = sum(bool(baseline[(t, "full")]["correct"]) for t in tasks if (t, "full") in baseline)
# fitted argmax: candidate c0 per task
arg_acc = vote_acc = cnt = 0
for t in tasks:
    tid = t.replace("arc1e-", "")
    j = search.get(tid)
    if j is None: continue
    cnt += 1
    r0 = fitted[0].get((t, f"S_{tid}_c0"))
    arg_acc += bool(r0 and r0.get("correct"))
    # 15 members over evidence-cell subsets; candidate set = top10 + identity
    items = j["top"][0].get("p_gold_items") or []
    ncell = len(items)
    votes = defaultdict(float)
    for m in range(15):
        scores = {}
        for k, c in enumerate(j["top"][:10]):
            pg = c.get("p_gold_items") or []
            tr = [p for ci, p in enumerate(pg) if ci % 15 != m]
            if tr: scores[k] = sum(tr)/len(tr)
        idr = j.get("full_reward")
        if idr is not None: scores["id"] = idr
        if not scores: continue
        bk = max(scores, key=scores.get)
        pg = (j["top"][bk].get("p_gold_items") if bk != "id" else None) or []
        held = [p for ci, p in enumerate(pg) if ci % 15 == m]
        w = sum(held)/len(held) if held else (idr or 0.0)
        rk = fitted[bk].get((t, f"S_{tid}_c{bk}" if bk != "id" else f"S_{tid}_id"))
        if rk is None: continue
        pick = rk.get("picks_verify") or rk.get("summary") or ("Y" if rk.get("correct") else "N")
        votes[("C" if rk.get("correct") else "W", bk)] += w
    if votes:
        best = max(votes, key=votes.get)
        vote_acc += best[0] == "C"
print(f"{tag}: n={n} | baseline {base_acc/n:.3f} | fitted-argmax {arg_acc/max(cnt,1):.3f} | "
      f"vote15 {vote_acc/max(cnt,1):.3f} (searched tasks {cnt})")
ident_best = sum(1 for j in search.values() if tuple(j["top"][0]["path"]) == tuple(range({"ds":28,"q3":36,"q35":32}[tag])))
print(f"  search: identity-best on {ident_best}/{len(search)} tasks")
