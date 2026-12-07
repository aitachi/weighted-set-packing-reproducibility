from pathlib import Path
from statistics import mean
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
tables = Path(__file__).resolve().parent / "tables"
with (tables / "auction_instances.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert len({r["id"] for r in rows}) == len(rows) == 12
import json
data = json.loads((tables.parent / "records" / "cats_audit.json").read_bytes())["results"]
fig = plt.figure(figsize=(6.5,4.3),layout="constrained")
grid = fig.add_gridspec(2,2,width_ratios=(2.4,1))
ax = fig.add_subplot(grid[0,:])
stages = fig.add_subplot(grid[1,0])
counts = fig.add_subplot(grid[1,1])
plt.rcParams["font.size"] = 8
ax.set_title("A   Differences across individual auctions", loc="left", fontsize=10)
for key, label, symbol in [("tofr_full","TOFR","o"),("goal_full","Tuned GOAL","s"),("heuristic","Value–degree","^")]:
    stages.plot(range(3), [data[key][k] for k in ("greedy","repair","search")], color={"tofr_full":"#286f73","goal_full":"#263e64","heuristic":"#984732"}[key], marker=symbol, label=label)
stages.set_xticks(range(3), ["Greedy","Repair","Search"])
stages.set_ylim(0, 32)
stages.set_ylabel("Mean gap (%)")
stages.set_title("B   Mean gap by decoding stage", loc="left", fontsize=10)
stages.spines[["right","top"]].set_visible(False)
stages.legend(loc="lower left", fontsize=7, ncol=2, frameon=False)
ax.axvline(0, color="0.45", lw=1, ls="--")
for y, group in enumerate(("Arbitrary", "Paths", "Regions", "Scheduling")):
    sample = sorted((r for r in rows if r["id"].split("_")[0] == group.lower()), key=lambda r:r["id"])
    assert len(sample) == 3
    delta = [float(r["typed_gap_pct"]) - float(r["value_degree_gap_pct"]) for r in sample]
    avg = mean(delta)
    print(group, delta, avg)
    ax.hlines([y-.14,y,y+.14], 0, delta, color="#8fb5b2", lw=1)
    ax.scatter(delta, [y-.14,y,y+.14], facecolors="white", edgecolors="#176e74", s=38, label="Auction" if y==0 else None)
    ax.scatter(avg, y, marker="D", color="#854516", s=30, label="Group mean" if y==0 else None)
ax.set_yticks(range(4), ["Arbitrary","Paths","Regions","Scheduling"])
ax.invert_yaxis()
ax.set_xlabel("Search gap difference (TOFR minus value–degree, percentage points)")
ax.spines[["right","top"]].set_visible(False)
ax.legend(loc="upper right",frameon=False,ncol=2)
differences = [float(r["typed_gap_pct"])-float(r["value_degree_gap_pct"]) for r in rows]
wins = sum(x < -1e-9 for x in differences)
losses = sum(x > 1e-9 for x in differences)
assert (wins, len(rows)-wins-losses, losses) == (3, 0, 9)
ax.set_title("A   Paired differences by auction distribution",loc="left",fontsize=10)
counts.barh(["Wins","Ties","Losses"],[wins,0,losses],color=["#286f73","#8493a1","#984732"])
counts.bar_label(counts.containers[0],padding=3)
counts.set(xlim=(0,12),xticks=[0,6,12],xlabel="Number of auctions")
counts.invert_yaxis()
counts.spines[["right","top"]].set_visible(False)
counts.set_title("C   TOFR vs rule",loc="left",fontsize=10)
fig.savefig(tables / "cats_paired.pdf")
