"""Vector schematics for the static packing evaluation and validate.decode."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "tables"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
NAVY, TEAL, RUST = "#263e64", "#286f73", "#984732"
FILLS = ["#eef2f7", "#eaf4f3", "#fbf1ed"]

def canvas():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    fig.subplots_adjust(left=.005, right=.995, bottom=.015, top=.99)
    ax.set(xlim=(0, 100), ylim=(0, 42))
    ax.axis("off")
    return fig, ax

def card(ax, x, y, w, h, title, lines, index):
    color = (NAVY, TEAL, RUST)[index]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.16,rounding_size=.8",
                               edgecolor=color,facecolor=FILLS[index],lw=.8))
    ax.text(x+1.2,y+h-1.2,title,va="top",fontsize=9,weight="bold",color=color)
    ax.text(x+1.2,y+h-4.5,lines,va="top",fontsize=8,linespacing=1.32,color="#202f40")

def arrow(ax,x,y,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",color=NAVY,lw=1))

fig,ax=canvas()
card(ax,1,27,30,14,"A   Pretrain TOFR","Masked reconstruction\n+ contrastive learning",0)
card(ax,35,27,30,14,"B   Adapt learned rankers","16 labeled support instances\nper family and seed",1)
card(ax,69,27,30,14,"C   Select checkpoint","Validation at 12, 60, 180 updates\nCA checkpoints transfer to CATS",2)
arrow(ax,31.2,34,34.8,34)
arrow(ax,65.2,34,68.8,34)
card(ax,1,2,30,20,"D   Weighted packing","Object values and incidence\ninduce resource conflicts.\nUse the same test instance\nfor each ranking.",0)
card(ax,35,2,30,20,"E   Independent rankings","Typed TOFR\nTuned GOAL (static scores)\nValue / square root of\n(1 + conflict degree)",1)
card(ax,69,2,30,20,"F   Paired evaluation","Shared feasible decoder\nCompare each objective with\nthe instance optimum. Record\ngap and end-to-end time.",2)
arrow(ax,31.2,12,34.8,12)
arrow(ax,65.2,12,68.8,12)
# The incidence sketch uses the same three bids as the worked decoder example.
fig.set_size_inches(7.2,4.0)
ax.set_ylim(-16,42)
for x,label in [(6,"a"),(14,"b"),(22,"c")]:
    ax.scatter(x,-4,s=85,c=NAVY,zorder=3)
    ax.text(x,-4,label,ha="center",va="center",color="white",fontsize=7,zorder=4)
for x,label in [(10,"X"),(18,"Y")]:
    ax.scatter(x,-12,s=86,c=TEAL,marker="s",zorder=3)
    ax.text(x,-12,label,ha="center",va="center",color="white",fontsize=7,zorder=4)
for x,x2 in [(6,10),(6,18),(14,10),(22,18)]:
    ax.plot([x,x2],[-4,-12],color="#778c96",lw=1)
ax.text(35,-3,"Illustrative incidence",fontsize=9,weight="bold",color=NAVY)
ax.text(35,-6,"Bid a uses both resources. Bids b and c use disjoint resources.",fontsize=8)
ax.text(35,-10,"A ranking changes which bid is visited first. Feasibility always",fontsize=8)
ax.text(35,-13,"uses the original incidence constraints.",fontsize=8)
fig.savefig(OUT/"packing_protocol.pdf")
plt.close(fig)

fig,ax=canvas()
card(ax,1,24,30,17,"A   Stable greedy order","Sort static scores; retain input\norder on ties. Accept the next\nobject if unblocked.",0)
card(ax,35,24,30,17,"B   Leave-one-out refill","Drop each selected object in\nturn. Keep the others. Refill in\norder, excluding that object.",1)
card(ax,69,24,30,17,"C   Best deterministic value","Compare the initial solution\nand every refill. Keep the\nhighest feasible objective.",2)
arrow(ax,31.2,32,34.8,32)
arrow(ax,65.2,32,68.8,32)
card(ax,1,2,30,17,"D   Same static scores","Standardize across objects.\nSeed the random generator\nfrom the instance hash.",0)
card(ax,35,2,30,17,"E   Randomized orders","Add independent Gumbel\nnoise and greedily fill from\nscratch. Repeat 32 times.",1)
card(ax,69,2,30,17,"F   Final selection","Compare all 32 candidates\nwith the deterministic best.\nRetain only strict gains.",2)
arrow(ax,31.2,10,34.8,10)
arrow(ax,65.2,10,68.8,10)
arrow(ax,84,23.8,84,19.2)
fig.savefig(OUT/"decoder_protocol.pdf")
plt.close(fig)
