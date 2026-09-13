"""Evidence-channel sanity gates for lm8 (run after PHASE=gates, before search).

Exit 1 (halts the sbatch chain) if the direct scaffold or the teacher-forced
gold-evidence channel looks broken -- the Ministral lesson: a bad scaffold
degrades BOTH direct accuracy and p_gold calibration, and must be caught
before 300-rollout MCTS burns two nodes for a day.
"""
import glob, json, os, statistics, sys
from collections import defaultdict

O = os.environ.get("LM8_OUT") or os.path.expanduser("~/polar_out")

def rows(d):
    out = {}
    for f in glob.glob(f"{O}/{d}/results.shard*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            out[r["id"]] = r
    return out

def qn(s): return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
def ok(r): return bool(r and (r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt")))))

direct = rows("lm8_mmlu_direct")
idev = rows("lm8_mmlu_idev")
per = defaultdict(lambda: [0, 0]); empty = 0
for i, r in direct.items():
    s = i.split("-test")[0]
    per[s][1] += 1; per[s][0] += ok(r)
    empty += not qn(r.get("answer"))
acc = sum(v[0]/v[1] for v in per.values())/len(per) if per else 0.0
er = empty/len(direct) if direct else 1.0
pg = [r["p_gold"] for r in idev.values() if r.get("p_gold") is not None]
med = statistics.median(pg) if pg else 0.0
conf = [r["ans_conf"] for r in direct.values() if r.get("ans_conf") is not None]
print(f"direct rows {len(direct)}  macro acc {acc:.3f}  empty {er:.1%}  ans_conf logged {len(conf)}")
print(f"idev rows {len(idev)}  p_gold median {med:.3f}  mean {sum(pg)/len(pg):.3f}" if pg else "idev rows 0")
fails = []
if len(direct) < 900: fails.append(f"direct rows {len(direct)}<900")
# floor lowered for lm8: llama-3.1-8B is a weak-regime model on this free-form bed
# (DS-7B direct was ~.33 here); scaffold already A/B-verified (.377 bare -> .497 sys)
if acc < 0.35: fails.append(f"direct acc {acc:.3f}<0.35")
if er > 0.05: fails.append(f"empty rate {er:.1%}>5%")
if len(conf) < 900: fails.append(f"ans_conf missing ({len(conf)})")
if len(idev) < 450: fails.append(f"idev rows {len(idev)}<450")
if med < 0.4: fails.append(f"p_gold median {med:.3f}<0.4")
if fails:
    print("GATE FAIL:", "; ".join(fails)); sys.exit(1)
print("GATE PASS")
