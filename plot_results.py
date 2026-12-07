"""Plot the time--shortfall trade-off using the audited summary."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":8,
                     "axes.labelsize":8,"axes.titlesize":9,
                     "xtick.labelsize":7.5,"ytick.labelsize":7.5})
root=Path(__file__).resolve().parent/"records"
with (root/"metrics.csv").open(encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(6.8,2.9),layout="constrained")
series=[("tofr_full","TOFR pretrained","#007967","o"),("goal_full","GOAL tuned","#395195","s"),
        ("goal_frozen","GOAL frozen","#9a5190","D"),("heuristic","Value/degree","#9d550c","^")]
for ax,f in zip(axes,("CA","RAP")):
    for arm,label,color,marker in series:
        points=sorted((r for r in rows if r["family"]==f and r["arm"]==arm),key=lambda r:int(r["n"]))
        for point, size in zip(points, (18,38,72), strict=True):
            ax.scatter(float(point["median_ms"]),float(point["search_pct"]),s=size,
                       marker=marker,color=color,label=label if size==18 else None)
    ax.set_xscale("log")
    ax.set_xlabel("Median end-to-end time (ms)")
    ax.set_title(("A   " if f=="CA" else "B   ")+f,loc="left",weight="bold")
    ax.grid(alpha=.25)
axes[0].set_ylabel("Mean optimality gap (%)")
fig.legend(*axes[1].get_legend_handles_labels(),loc="outside lower center",ncols=4,fontsize=7,frameon=False)
fig.savefig(root.parent/"tables"/"time_quality.pdf")

