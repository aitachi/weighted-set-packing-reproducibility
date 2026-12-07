"""Descriptive follow-up figures from archived records."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
records = root / "records"
def rows(name):
    with (records / (name + ".csv")).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))
plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
colors = ["#00796b","#385389","#a65320"]
def panels():
    return plt.subplots(1,2,figsize=(5.6,2.35),layout="constrained")
def save(fig,name):
    for label,ax in zip("AB",fig.axes):
        ax.set_title(label+"   "+ax.get_title(),loc="left",fontsize=9,weight="bold")
        ax.set_title("")
    fig.savefig(root/"tables"/(name+".pdf"))
    plt.close(fig)
learning=rows("learning")
fig,axes=panels()
for ax,f in zip(axes,("CA","RAP")):
    for arm,label,color in zip(("tofr_full","goal_full"),("TOFR","Tuned GOAL"),colors):
        a=np.array([[float(row["val_"+str(s)]) for s in (12,60,180)] for row in learning if row["family"]==f and row["arm"]==arm])
        assert a.shape==(8,3)
        ax.plot([12,60,180],a.T,color=color,alpha=.22,lw=.7)
        ax.plot([12,60,180],a.mean(0),color=color,label=label,marker="o")
    ax.set(title=f,xticks=[12,60,180],xlabel="Adaptation updates",ylim=(0,1.03))
axes[0].set_ylabel("Validation value / reference")
fig.legend(*axes[1].get_legend_handles_labels(),loc="outside lower center",ncols=2,fontsize=7,frameon=False)
save(fig,"checkpoint_profiles")
solver=rows("solver_operating_points")
fig,axes=panels()
for ax,f in zip(axes,("CA","RAP")):
    limits=[.05,1,30]
    configs=[(method,n) for method in ("CBC","CP-SAT") for n in (96,128)]
    arr=np.array([[int(next(r["optimal"] for r in solver if
        (r["family"],r["method"],int(r["n"]),float(r["limit_s"]))==(f,method,n,t)))
        for t in limits] for method,n in configs])
    ax.imshow(arr,cmap="Blues",vmin=0,vmax=24,aspect="auto")
    for (i,j),count in np.ndenumerate(arr):
        ax.text(j,i,str(count),ha="center",va="center",color="white" if count>13 else "#203347")
    ax.set(xticks=range(3),xticklabels=["0.05","1","30"],xlabel="Independent time limit (s)",
           yticks=range(4),yticklabels=[f"{method}, {n}" for method,n in configs],title=f)
save(fig,"solver_proofs")
paired=rows("paired")
fig,axes=panels()
for ax,f in zip(axes,("CA","RAP")):
    for j,arm in enumerate(("srr_off","wrong_relation","cda_off")):
        r=next(r for r in paired if (r["family"],r["n"],r["comparison"],r["decoder"])==(f,"96",arm,"greedy"))
        lo,d,hi=map(float,[r["lo"],r["delta_pp"],r["hi"]])
        ax.hlines(j,lo,hi,color=colors[j]); ax.scatter(d,j,color=colors[j],s=22); ax.text(d,j-.18,f"{d:+.2f}",ha="center",fontsize=7)
    ax.axvline(0,color=".55",ls=":",lw=1)
    ax.set(yticks=range(3),yticklabels=["No conflict path","Permuted edges","Sparse source"] if f=="CA" else [],title=f,xlim=(-5,11),ylim=(2.5,-.5),xlabel="Control minus full (pp)")
save(fig,"relation_controls")
refs=[r for i in (0,1) for r in json.loads((records/f"cats_ref_{i}.json").read_bytes())]
pred=json.loads((records/"cats_predictions.json").read_bytes())
fig,axes=panels()
for ax,id in zip(axes,("scheduling_400_50_1","regions_400_50_2")):
    r=next(r for r in refs if r["id"]==id)
    a=np.asarray(r["a"],dtype=int);deg=(a@a.T>0).sum(axis=1)-1
    price=np.asarray(r["w"])/r["price_multiplier"]
    ax.scatter(deg,price,s=6,color=".79",alpha=.7,label="All bids")
    for arm,label,m,c in zip(("heuristic","tofr_full_s0"),("Rule","TOFR, seed 0"),("o","x"),colors):
        ids=next(x for x in pred[arm] if x["id"]==id)["selected"][2]
        ax.scatter(deg[ids],price[ids],s=19,marker=m,color=c if m=="x" else "none",**({"edgecolors":c} if m=="o" else {}),label=label,lw=.8)
    row=next(item for item in csv.DictReader((root/"tables"/"auction_instances.csv").read_text().splitlines()) if item["id"]==id)
    delta=float(row["typed_gap_pct"])-float(row["value_degree_gap_pct"])
    ax.text(.03,.97,f"8-seed gap contrast: {delta:+.2f} pp",transform=ax.transAxes,va="top",
            fontsize=7,bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    ax.set(title=id.replace("_400_50_"," #").capitalize(),xlabel="Conflict degree")
axes[0].set_ylabel("Bid value (auction units)")
fig.legend(*axes[1].get_legend_handles_labels(),loc="outside lower center",ncols=3,fontsize=7,frameon=False)
save(fig,"auction_bids")
