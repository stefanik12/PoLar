import json, math, random
from collections import defaultdict
from arc_select_experiments import load_rows
pool=json.load(open("pool_arc_oneshot.json")); rids=[str(r["id"]) for r in pool if str(r["id"])!="full"]
meta={}
for l in open("data/arc1-oneshot-train.jsonl"):
    r=json.loads(l); meta[r["id"]]=(r["task_id"],r["role"])
ev=defaultdict(dict); out=defaultdict(dict); fo=defaultdict(dict)
for r in load_rows("/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_demo_evidence"):
    m=meta.get(str(r["id"])); rid=str(r.get("route_id"))
    if m and rid in set(rids) and "margin" in r and m[1] in ("fitA","fitB"): ev[(m[0],rid)][m[1]]=r
for r in load_rows("/data/IKOU/experiments/0371_aimo/PoLar/outputs/arc_oneshot_verfull"):
    m=meta.get(str(r["id"])); rid=str(r.get("route_id"))
    if not m or m[1] not in ("testA","testB"): continue
    if rid in set(rids): out[(m[0],rid)][m[1]]=bool(r["correct"])
    if rid=="full": fo[m[0]][m[1]]=bool(r["correct"])
tasks=[t for t in sorted({a for a,_ in ev}&{a for a,_ in out})
       if all(len(ev.get((t,r),{}))==2 for r in rids) and all(len(out.get((t,r),{}))==2 for r in rids)]
N=len(tasks)
F={}
for t in tasks:
    for r in rids:
        a,b=ev[(t,r)]["fitA"],ev[(t,r)]["fitB"]
        F[(t,r)]={"pgold":(a["p_gold"]+b["p_gold"])/2,"pass2":int(a["correct"])+int(b["correct"])}
Y={(t,r):int(out[(t,r)]["testA"])+int(out[(t,r)]["testB"]) for t in tasks for r in rids}
tot={r:sum(F[(t,r)]["pass2"] for t in tasks) for r in rids}
def prior(t,r): return (tot[r]-F[(t,r)]["pass2"])/(2*(N-1))

# the two policies, per task, as a score out of 2
PP = {t: Y[(t, max(sorted(rids), key=lambda r: F[(t,r)]["pgold"]))] for t in tasks}          # own demos only
CONST = {t: Y[(t, max(sorted(rids), key=lambda r: prior(t,r)))] for t in tasks}               # best fixed (demo prior)
FULL = {t: int(fo[t]["testA"])+int(fo[t]["testB"]) for t in tasks}
acc=lambda d: sum(d.values())/(2*N)
print("Same %d tasks, scored on held-out option orderings\n"%N)
print("   full depth                                    %.3f"%acc(FULL))
print("   BEST FIXED program (validation-set prior)      %.3f"%acc(CONST))
print("   PER-PROBLEM, own 2 demos only                  %.3f"%acc(PP))
# cross-fitted best fixed, for reference (choose on half the tasks, score on the other)
rng=random.Random(0); cf=[]
for _ in range(200):
    ts=tasks[:]; rng.shuffle(ts); h=len(ts)//2
    for tr,te in ((ts[:h],ts[h:]),(ts[h:],ts[:h])):
        b=max(rids,key=lambda r: sum(Y[(t,r)] for t in tr))
        cf.append(sum(Y[(t,b)] for t in te)/(2*len(te)))
print("   BEST FIXED, cross-fitted on test labels        %.3f"%(sum(cf)/len(cf)))
print()
def sign(a,b,na,nb):
    w=sum(1 for t in tasks if a[t]>b[t]); l=sum(1 for t in tasks if a[t]<b[t]); n=w+l
    p=2*min(sum(math.comb(n,i) for i in range(w,n+1)),sum(math.comb(n,i) for i in range(0,w+1)))/2**n
    print("   %-28s vs %-22s better %3d / worse %3d / net %+4d  p=%.3g"%(na,nb,w,l,w-l,min(p,1.0)))
sign(PP,CONST,"per-problem (own demos)","best fixed program")
sign(PP,FULL,"per-problem (own demos)","full depth")
sign(CONST,FULL,"best fixed program","full depth")
# how often do they pick the same program?
same=sum(1 for t in tasks if max(sorted(rids),key=lambda r: F[(t,r)]["pgold"])==max(sorted(rids),key=lambda r: prior(t,r)))
print("\n   the two policies choose the SAME program on %d/%d tasks (%.0f%%)"%(same,N,100*same/N))
from collections import Counter
c=Counter(max(sorted(rids),key=lambda r: F[(t,r)]["pgold"]) for t in tasks)
print("   per-problem policy uses %d distinct programs; top: %s"%(len(c),c.most_common(4)))
