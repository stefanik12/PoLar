import json, math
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
F={}
for t in tasks:
    for r in rids:
        a,b=ev[(t,r)]["fitA"],ev[(t,r)]["fitB"]
        F[(t,r)]={"marg":(a["margin"]+b["margin"])/2,"pgold":(a["p_gold"]+b["p_gold"])/2,
                  "marg_min":min(a["margin_min"],b["margin_min"])}
Y={(t,r):int(out[(t,r)]["testA"])+int(out[(t,r)]["testB"]) for t in tasks for r in rids}
N=len(tasks)
def zf(t,k):
    v=[F[(t,r)][k] for r in rids]; mu=sum(v)/len(v)
    sd=(sum((x-mu)**2 for x in v)/len(v))**.5 or 1.0
    return {r:(F[(t,r)][k]-mu)/sd for r in rids}
Z={k:{t:zf(t,k) for t in tasks} for k in ("marg","pgold","marg_min")}
sc={
 "pgold":                    lambda t,r: F[(t,r)]["pgold"],
 "marg":                     lambda t,r: F[(t,r)]["marg"],
 "marg_min":                 lambda t,r: F[(t,r)]["marg_min"],
 "pgold+marg (z-sum)":       lambda t,r: Z["pgold"][t][r]+Z["marg"][t][r],
 "pgold+marg+marg_min":      lambda t,r: Z["pgold"][t][r]+Z["marg"][t][r]+Z["marg_min"][t][r],
}
def run(f): return sum(Y[(t,max(sorted(rids),key=lambda r: f(t,r)))] for t in tasks)/(2*N)
fa=sum(int(fo[t]["testA"])+int(fo[t]["testB"]) for t in tasks)/(2*N)
print("PURE PER-PROBLEM (own 2 demos only; no validation set, no tuned hyper-parameter)")
print("n=%d tasks, scored on held-out option orderings\n"%N)
print("   full depth (no selection)              %.3f"%fa)
best=("",0.0)
for name,f in sc.items():
    a=run(f)
    print("   argmax %-30s %.3f"%(name,a))
    if a>best[1]: best=(name,a)
f=sc[best[0]]; w=l=0
for t in tasks:
    r=max(sorted(rids),key=lambda x: f(t,x))
    a=Y[(t,r)]; b=int(fo[t]["testA"])+int(fo[t]["testB"])
    if a>b: w+=1
    elif a<b: l+=1
n=w+l; p=sum(math.comb(n,i) for i in range(w,n+1))/2**n
print("\n   BEST = %s  at %.3f  (full depth %.3f, +%.1f points)"%(best[0],best[1],fa,100*(best[1]-fa)))
print("   paired vs full depth: better %d tasks, worse %d, net %+d, sign-test p=%.2g"%(w,l,w-l,p))
