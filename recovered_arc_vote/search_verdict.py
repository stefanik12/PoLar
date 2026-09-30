"""First-N comparison: searched-PP vs direct vs cot10k vs pool-PP, matched subjects."""
import json, glob, sys
from collections import defaultdict
O = "/home/xstefan3/PP/out"
def qn(s):
    return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def per(d):
    p = defaultdict(lambda: [0, 0])
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); s = r["id"].split("-test")[0]
            ok = r.get("correct") or (qn(r.get("answer")) == qn(r.get("gt")) and qn(r.get("gt")))
            p[s][1] += 1; p[s][0] += bool(ok)
    return p
ds_s = per("ds_mmlu_ppsearch"); q3_s = per("q3_mmlu_ppsearch")
common = sorted(set(s for s, v in ds_s.items() if v[1] >= 20) &
                set(s for s, v in q3_s.items() if v[1] >= 20))[:10]
print("matched subjects (%d): %s\n" % (len(common), ", ".join(common)))
def m(p, sel): return sum(p[s][0]/p[s][1] for s in sel)/len(sel)
rows = [
 ("DeepSeek-7B", [("direct", per("ds7b_mmlu_direct_s")), ("cot10k", per("ds7b_mmlu_cot10k_s")),
                  ("ppSearch", ds_s)]),
 ("Qwen3-8B", [("direct", per("q3_mmlu_direct_s")), ("cot10k", per("q3_mmlu_cot10k_s")),
               ("poolArg", per("q3_mmlu_pp_arg")), ("ppSearch", q3_s)]),
]
for name, arms in rows:
    print(name + ": " + "  ".join(f"{a} {m(p, common):.3f}" for a, p in arms))
# per-subject detail for the searched arm vs direct
print()
for name, dp, sp in [("DS", per("ds7b_mmlu_direct_s"), ds_s), ("Q3", per("q3_mmlu_direct_s"), q3_s)]:
    print(name + " per-subject direct->ppSearch: " + "  ".join(
        f"{s.split('_')[0][:9]}{dp[s][0]/dp[s][1]:.2f}->{sp[s][0]/sp[s][1]:.2f}" for s in common))
