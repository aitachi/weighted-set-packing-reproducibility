"""Validate archived witnesses and generate manuscript tables from run records."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np

ROOT=Path(__file__).resolve().parent
DRAFT=ROOT.parent/"tables"
ARMS=["tofr_full","tofr_scratch","goal_full","goal_frozen","goal_scratch","heuristic"]
LABELS=["TOFR pretrained","TOFR random","GOAL tuned","GOAL frozen","GOAL random","Value/degree"]
rng=np.random.default_rng(5192)
allrows=[]
solverrows=[]
learning=[]
total_gpu=0
total_cpu=0
summary={}
paired=[]
decode_check=0


def load(name):
    return json.loads((ROOT/name).read_bytes())


for f in ("CA","RAP"):
    host="wen02" if f=="CA" else "wen03"
    total_gpu+=load(f"raw/{host}/{f}_replay_cost.json")["wall_s"]
    for i in range(3):
        total_gpu+=load(f"raw/{host}/typed_source_s{i}.json")["wall_s"]
        total_gpu+=load(f"raw/{host}/typed_sparse_source_s{i}.json")["wall_s"]
    base=load(f"stress_{f}.json")
    assert len(base)==128 and sum(d["split"]=="test" for d in base)==48
    assert {s:sum(d["split"]==s for d in base) for s in ("train","validation","test")}=={"train":64,"validation":16,"test":48}
    for row in base:
        if row["split"]=="test":
            continue
        a,w=np.array(row["a"]),np.array(row["w"])
        label=row["label"]
        assert (a[label].sum(0)<=1).all()
        objective=int(w[label].sum())
        assert any(o["status"]=="OPTIMAL" and o["objective"]==objective for o in row["runs"])
    seen=set()
    for row in base+load(f"large_{f}.json"):
        a=np.array(row["a"])
        content=hashlib.sha256(a.tobytes()+np.array(row["w"]).tobytes()).hexdigest()
        assert content not in seen
        seen.add(content)
    train={r["id"] for r in base if r["split"]=="train"}
    supports={}
    for scale in (96,128,240):
        large=scale==240
        dataset=load(f"large_{f}.json") if large else [r for r in base if r["split"]=="test"]
        data={r["id"]:r for r in dataset if len(r["a"])==scale}
        short={} if large else {r["id"]:r["runs"] for r in load(f"short_{f}.json")}
        opts={}
        for id,r in data.items():
            a,w=np.array(r["a"]),np.array(r["w"])
            payload={k:r[k] for k in ("id","family","split","a","w")}
            assert hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==r["sha256"]
            L=max(o["objective"] for o in r["runs"] if o["objective"] is not None)
            U=min(o["bound"] for o in r["runs"] if o["status"] in ("OPTIMAL","FEASIBLE") and o["bound"]>=L-1e-5)
            assert L<=U+1e-5
            assert any(o["status"]=="OPTIMAL" and abs(o["objective"]-U)<1e-5 for o in r["runs"])
            opts[id]=(L,U)
            for o in r["runs"]+short.get(id,[]):
                if o["selected"] is not None:
                    assert (a[o["selected"]].sum(0)<=1).all()
                    assert int(w[o["selected"]].sum())==o["objective"]<=U+1e-5
                    if o["status"]=="OPTIMAL":
                        assert abs(o["objective"]-U)<1e-5
                total_cpu+=o["cpu_s"]
                solverrows.append(dict(family=f,n=scale,id=id,upper=U,lower=L,**{k:o[k] for k in ("method","limit_s","status","objective","bound","wall_s","cpu_s")}))
        gaps={}
        comparisons_here=ARMS if large else ARMS+["srr_off","wrong_relation","cda_off"]
        for arm in comparisons_here:
            per_seed=[]
            timing=[]
            for seed in (range(1) if arm=="heuristic" else range(8)):
                tag=f"{arm}_s{seed}"+("_large" if large else "") if arm!="heuristic" else ("large_" if large else "")+"heuristic"
                r=load(f"raw/{host}/{f}_{tag}.json")
                if arm!="heuristic" and scale==96:
                    total_gpu+=r["wall_s"]
                    assert len(set(r["support"]))==16 and set(r["support"])<=train
                    assert supports.setdefault(seed,r["support"])==r["support"]
                    assert [x["steps"] for x in r["learning"]]==[12,60,180]
                    assert max(r["learning"],key=lambda x:x["validation_greedy_ratio"])["steps"]==r["selected_steps"]
                    assert all(0<=x["validation_greedy_ratio"]<=1 for x in r["learning"])
                    learning.append(dict(family=f,arm=arm,seed=seed,steps=r["selected_steps"],trainable=r["trainable"],adaptation_s=r["adaptation_s"],**{f"val_{x['steps']}":x["validation_greedy_ratio"] for x in r["learning"]}))
                if large:
                    total_gpu+=sum(x["end_to_end_s"] for x in r["results"])
                rows={x["id"]:x for x in r["results"] if x["id"] in data}
                assert set(rows)==set(data)
                values=[]
                for id,x in sorted(rows.items()):
                    d=data[id]
                    assert d["sha256"]==x["sha256"]
                    a,w=np.array(d["a"]),np.array(d["w"])
                    L,U=opts[id]
                    assert x["value"]==sorted(x["value"])
                    for chosen,v in zip(x["selected"],x["value"]):
                        assert len(chosen)==len(set(chosen)) and all(0<=j<len(w) for j in chosen)
                        assert (a[chosen].sum(0)<=1).all() and w[chosen].sum()==v<=U+1e-5
                        decode_check+=1
                    values.append([(U-v)/U for v in x["value"]])
                    timing.append(x["end_to_end_s"])
                per_seed.append(values)
            a=np.asarray(per_seed)
            gaps[arm]=a
            allrows.append(dict(family=f,n=scale,arm=arm,instances=len(data),certified=sum(abs(L-U)<1e-5 for L,U in opts.values()),
                greedy_pct=100*a[:,:,0].mean(),repair_pct=100*a[:,:,1].mean(),search_pct=100*a[:,:,2].mean(),
                median_ms=1000*median(timing),p95_ms=1000*np.percentile(timing,95)))
        for comparison in comparisons_here:
            if comparison=="tofr_full" or comparison=="goal_scratch":
                continue
            delta=(gaps[comparison]-gaps["tofr_full"])*100
            assert delta.shape==(8,len(data),3)
            seed_idx=rng.integers(0,8,(4000,8))
            case_idx=rng.integers(0,len(data),(4000,len(data)))
            ci=np.percentile(delta[seed_idx[:,:,None],case_idx[:,None,:],:].mean((1,2)),[2.5,97.5],axis=0)
            for k,mode in enumerate(("greedy","repair","search")):
                paired.append(dict(family=f,n=scale,comparison=comparison,decoder=mode,delta_pp=delta[:,:,k].mean(),lo=ci[0,k],hi=ci[1,k]))
        summary[f,scale]=sum(abs(L-U)<1e-5 for L,U in opts.values())


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


write("metrics.csv",allrows)
write("solver_witness_summary.csv",solverrows)
operating_points=[]
for family,n,method,limit in sorted({(r["family"],r["n"],r["method"],r["limit_s"]) for r in solverrows}):
    rows=[r for r in solverrows if (r["family"],r["n"],r["method"],r["limit_s"])==(family,n,method,limit)]
    found=[r for r in rows if r["objective"] is not None]
    operating_points.append(dict(family=family,n=n,method=method,limit_s=limit,instances=len(rows),
        feasible=len(found),optimal=sum(r["status"]=="OPTIMAL" for r in rows),
        median_ms=1000*median(r["wall_s"] for r in rows),
        conditional_mean_shortfall_pct=100*np.mean([(r["upper"]-r["objective"])/r["upper"] for r in found]) if found else ""))
write("solver_operating_points.csv",operating_points)
write("learning.csv",learning)
write("paired.csv",paired)
(ROOT/"audit.json").write_text(json.dumps(dict(neural_solutions=decode_check,model_runs=len(learning),gpu_process_hours=total_gpu/3600,cpu_test_core_hours=total_cpu/3600),indent=2))

T=[r"\subsection{Longer adaptation and scale stress test}",
   r"Table~\ref{tab:validation} reports the quality and time of the common 32-proposal search. Table~\ref{tab:pairs} gives paired greedy comparisons. Within each row, the three median times correspond, in order, to pretrained TOFR, fully tuned GOAL, and the value--degree rule. Each time includes feature construction, inference when used, all decoding stages, and feasibility checks.",
   r"\begin{table}[t]\caption{Generated packing instances. Quality entries are mean percentage gaps after search. $\Delta$ is value/degree minus TOFR in percentage points; negative values favor the rule. Brackets give descriptive 95\% percentile bootstrap intervals. Time is median end-to-end milliseconds for TOFR/GOAL/rule (T/G/H), pooled over recorded instance evaluations.}\label{tab:validation}",
   r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}\begin{tabular}{llrrrrr}\toprule Family & Objects & TOFR & GOAL & Rule & $\Delta$ [95\% CI] & Time T/G/H\\\midrule"]
for f in ("CA","RAP"):
    for n in (96,128,240):
        rs={r["arm"]:r for r in allrows if r["family"]==f and r["n"]==n}
        selected=[rs[k] for k in ("tofr_full","goal_full","heuristic")]
        delta=next(r for r in paired if (r["family"],r["n"],r["comparison"],r["decoder"])==(f,n,"heuristic","search"))
        interval=f"{delta['delta_pp']:+.2f} [{delta['lo']:+.2f}, {delta['hi']:+.2f}]"
        T.append(f"{f} & {n} & "+" & ".join(f"{r['search_pct']:.2f}" for r in selected)+" & "+interval+" & "+"/".join(f"{r['median_ms']:.1f}" for r in selected)+r"\\")
T += [r"\bottomrule\end{tabular}\end{table}",
      r"\begin{table}[t]\caption{Paired greedy optimality-gap differences, GOAL minus TOFR, in percentage points. Positive differences favor TOFR. The 95\% intervals jointly resample adaptation seeds and test instances.}\label{tab:pairs}",
      r"\centering\small\begin{tabular}{lrrr}\toprule Family & Objects & Tuned GOAL & Frozen GOAL\\\midrule"]
for f in ("CA","RAP"):
    for n in (96,128,240):
        sel=[next(r for r in paired if (r["family"],r["n"],r["comparison"],r["decoder"])==(f,n,mode,"greedy")) for mode in ("goal_full","goal_frozen")]
        T.append(f"{f} & {n} & "+" & ".join(f"{r['delta_pp']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" for r in sel)+r"\\")
T += [r"\bottomrule\end{tabular}\end{table}",
      r"Table~\ref{tab:mechanism} compares the relation controls at matched downstream budgets. Positive differences favor the full reconstruction.",
      r"\begin{table}[t]\caption{Paired changes in mean greedy optimality gap, using the 96-object follow-up. Values are percentage points for control minus full TOFR.}\label{tab:mechanism}",
      r"\centering\begin{tabular}{lrrr}\toprule Family & Conflict channel removed & Permuted relations & Sparse sources\\\midrule"]
for f in ("CA","RAP"):
    sel=[next(r for r in paired if (r["family"],r["n"],r["comparison"],r["decoder"])==(f,96,mode,"greedy"))
         for mode in ("srr_off","wrong_relation","cda_off")]
    T.append(f"{f} & "+" & ".join(f"{r['delta_pp']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" for r in sel)+r"\\")
T += [r"\bottomrule\end{tabular}\end{table}"]
for f in ("CA","RAP"):
    ns=[r for r in learning if r["family"]==f]
    counts=[sum(r["steps"]==s for r in ns) for s in (12,60,180)]
    assert len(ns)==64 and sum(counts)==len(ns)
    T.append(f"For {f}, validation selected 12, 60, and 180 updates in {counts[0]}, {counts[1]}, and {counts[2]} of {len(ns)} runs, respectively. The strongest classical bound met the best incumbent for {summary[f,96]} of 24 instances at 96 objects, {summary[f,128]} of 24 at 128 objects, and {summary[f,240]} of 16 at 240 objects.")
T += [r"\begin{table}[t]\caption{Classical solver checks. Numbers show feasible/proven optimal across the 48 smaller or 16 larger test cases in each family. Limits apply to solver search.}\label{tab:exact}",
      r"\centering\small\begin{tabular}{llrrr}\toprule Family & Objects & Limit (s) & CP-SAT & CBC\\\midrule"]
for f in ("CA","RAP"):
    for limits, label in (((.05,1,30),"96/128"),((1,30),"240")):
        for limit in limits:
            counts=[]
            for engine in ("CP-SAT","CBC"):
                rs=[r for r in solverrows if r["family"]==f and (r["n"]==240)==(label=="240") and r["method"]==engine and r["limit_s"]==limit]
                counts.append(f"{sum(r['objective'] is not None for r in rs)}/{sum(r['status']=='OPTIMAL' for r in rs)}")
            T.append(f"{f} & {label} & {limit:g} & "+" & ".join(counts)+r"\\")
T += [r"\bottomrule\end{tabular}\end{table}",
      r"Table~\ref{tab:exact} gives the observed feasibility and proof rates under shorter and longer solver limits. A time limit can expire before a solver finds a feasible solution. We retain those cases in the feasibility denominator."]
(DRAFT/"validation_results.tex").write_text("\n".join(T)+"\n",encoding="utf-8")
print((ROOT/"audit.json").read_text())

