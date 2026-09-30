"""Oracle over the per-task searched candidates (top-10 + identity), test labels known."""
import json, glob, sys
base, tag = sys.argv[1:3]
def rows(d):
    out = {}
    for f in glob.glob(f"{base}/out/{d}/results.shard*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except: continue
            out[r["id"]] = bool(r.get("correct"))
    return out
fit = {k: rows(f"arc2_{tag}v2_fit_c{k}") for k in list(range(10)) + ["id"]}
baseline = rows(f"arc2_{tag}_base")
tasks = sorted(baseline)
oracle = anyc = 0
per_k = {k: 0 for k in fit}
for t in tasks:
    hits = [k for k in fit if fit[k].get(t)]
    if hits: oracle += 1
    for k in hits: per_k[k] += 1
n = len(tasks)
print(f"{tag}: n={n} | baseline {sum(baseline.values())/n:.3f} | "
      f"oracle(any of 10 searched + identity) {oracle/n:.3f}")
print("  per-candidate pass counts:", {k: v for k, v in per_k.items() if v})
