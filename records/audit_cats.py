from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import mean,median
import numpy as np

root=Path(__file__).resolve().parent
records=[r for i in (0,1) for r in json.loads((root/f"cats_ref_{i}.json").read_bytes())]
assert len(records)==len({d["id"] for d in records})==12
instances={}
matrix={}
for d in records:
    source=(root/"cats"/(d["id"]+".txt")).read_bytes()
    assert hashlib.sha256(source).hexdigest()==d["sha256"]
    bids=[line.split() for line in source.decode("ascii").splitlines() if line.split() and line.split()[0].isdigit()]
    assert len(bids)==len(d["w"])
    for a,w,original in zip(d["a"],d["w"],bids):
        assert set(np.flatnonzero(a))==set(map(int,original[2:-1]))
        assert Decimal(original[1])*d["price_multiplier"]==w
    a,w=np.asarray(d["a"]),np.asarray(d["w"])
    best=max(r["objective"] for r in d["runs"] if r["objective"] is not None)
    bound=min(r["bound"] for r in d["runs"] if r["bound"]>=best-1e-5 and r["status"] in ("OPTIMAL","FEASIBLE"))
    assert any(r["status"]=="OPTIMAL" and abs(r["objective"]-bound)<1e-5 for r in d["runs"])
    for row in d["runs"]:
        if row["selected"] is not None:
            assert (a[row["selected"]].sum(0)<=1).all()
            assert w[row["selected"]].sum()==row["objective"]<=bound+1e-5
    instances[d["id"]]=(best,bound)
    matrix[d["id"]]=a,w

data=json.loads((root/"cats_predictions.json").read_bytes())
assert len(data)==41
report={}
for arm in ("heuristic","goal_full","goal_frozen","goal_scratch","tofr_full","tofr_scratch"):
    group=[d for k,rows in data.items() if k==arm or k.startswith(arm+"_s") for d in rows]
    assert len(group)==(12 if arm=="heuristic" else 96)
    for r in group:
        a,w=matrix[r["id"]]
        assert r["sha256"]==next(d["sha256"] for d in records if d["id"]==r["id"])
        for s,v in zip(r["selected"],r["value"]):
            assert len(s)==len(set(s)) and all(0<=j<len(w) for j in s)
            assert (a[s].sum(0)<=1).all()
            assert w[s].sum()==v<=instances[r["id"]][1]+1e-5
    gaps=[100*mean((instances[r["id"]][1]-r["value"][k])/instances[r["id"]][1] for r in group) for k in range(3)]
    report[arm]=dict(greedy=gaps[0],repair=gaps[1],search=gaps[2],ms=1000*median(r["end_to_end_s"] for r in group))
certified=sum(abs(l-u)<1e-5 for l,u in instances.values())
results=dict(certified=certified,neural_solutions=40*12*3,heuristic_solutions=12*3,
             cpu_h=sum(r["cpu_s"] for d in records for r in d["runs"])/3600,
             gpu_h=sum(r["end_to_end_s"] for k,rows in data.items() if k!="heuristic" for r in rows)/3600,
             results=report)
(root/"cats_audit.json").write_text(json.dumps(results,indent=2))
lines=[r"\subsection{Public auction instances}",
       r"We additionally tested 12 full instances from the Combinatorial Auction Test Suite distributed by \citet{andrade2015wdp}. We took the three published files with nominally 400 bids and 50 goods from each of the arbitrary, paths, regions, and scheduling distributions. Dummy goods preserve bidder-level exclusion. Prices were converted to exact scaled integers for both decoding and reference solvers. For neural input only, prices were scaled to median 65. The models used the checkpoints selected on the generated auction validation set.",
       f"The tightest classical bounds and best incumbents agree on {certified} of the 12 instances.",
       r"Table~\ref{tab:cats} reports mean shortfall to the tightest upper bound and median end-to-end time.",
       r"\begin{table}[t]\caption{Public auctions. Quality columns give mean percentage gaps to the certified optimum. Time is the median over all recorded instance evaluations through the 32-proposal search, including feasibility checks; learned rankings include eight adaptation seeds per instance.}\label{tab:cats}\centering",
       r"\begin{tabular}{lrrrr}\toprule Ranking & Greedy & Repair & Search & Time (ms)\\\midrule"]
for key,label in [("tofr_full","TOFR pretrained"),("goal_full","GOAL tuned"),("goal_frozen","GOAL frozen"),("goal_scratch","GOAL random init."),("tofr_scratch","TOFR random init."),("heuristic","Value/degree")]:
    r=report[key]
    lines.append(f"{label} & {r['greedy']:.2f} & {r['repair']:.2f} & {r['search']:.2f} & {r['ms']:.1f}"+r"\\")
lines.append(r"\bottomrule\end{tabular}\end{table}")
(root.parent/"tables"/"cats_results.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps(results,indent=2))

