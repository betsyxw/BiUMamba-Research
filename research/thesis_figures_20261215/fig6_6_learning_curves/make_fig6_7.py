
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
D="/workspace/figures/fractaldb_learning_curves_20261213"
H=json.load(open(D+"/data/fdb1k/pretraining_history.json"))
ep=[h["epoch"] for h in H]; loss=[h["loss"] for h in H]; acc=[h["accuracy"]*100 for h in H]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],"font.size":10,"axes.labelsize":11,"axes.titlesize":11,
 "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":0.8})
fig,(a,b)=plt.subplots(1,2,figsize=(10.2,4.0))
c="#1f4e79"
for ax in (a,b):
    ax.grid(True,color="#d9d9d9",lw=0.6,alpha=0.8); ax.set_axisbelow(True); ax.set_xlim(-1.5,93.5); ax.set_xticks([1,15,30,45,60,75,90]); ax.set_xlabel("Epoch")
    ax.axvline(84.5,color="#9a9a9a",ls=(0,(4,3)),lw=0.9)
a.plot(ep,loss,color=c,lw=1.8,label="Training loss")
a.set_yscale("log"); a.set_ylabel("Cross-entropy loss (log scale)"); a.set_title("(a) Loss vs. Epoch",loc="left",fontweight="bold")
a.plot(90,loss[-1],"o",color=c,ms=4.5)
a.annotate("Epoch 90\nLoss 0.0529",xy=(90,loss[-1]),xytext=(58,0.55),fontsize=9,color="#222",ha="left",
  arrowprops=dict(arrowstyle="-",color="#777",lw=0.8,connectionstyle="arc3,rad=0.0"))
a.text(83.8,7.5,"Training\nresumed",fontsize=8,color="#555",ha="right",va="top",linespacing=1.2)
a.set_ylim(0.03,9)
a.legend(loc="lower left",frameon=False,fontsize=9)
b.plot(ep,acc,color=c,lw=1.8,label="Training accuracy")
b.set_ylabel("Top-1 accuracy (%)"); b.set_title("(b) Accuracy vs. Epoch",loc="left",fontweight="bold")
b.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.0f}"))
b.axhline(0.1,color="#b05050",lw=0.9,ls=":"); b.text(30,4.5,"chance level (0.1%)",fontsize=8,color="#b05050")
b.plot(90,acc[-1],"o",color=c,ms=4.5)
b.annotate("Epoch 90\nAcc 98.92%",xy=(90,acc[-1]),xytext=(58,66),fontsize=9,color="#222",ha="left",
  arrowprops=dict(arrowstyle="-",color="#777",lw=0.8))
b.set_ylim(-3,103)
b.legend(loc="lower right",frameon=False,fontsize=9,bbox_to_anchor=(1.0,0.12))
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(f"{D}/fig6_7_fractaldb1k_learning_curves.{ext}",dpi=300,facecolor="white")
print("ok")
