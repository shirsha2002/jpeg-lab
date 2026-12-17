"""Create reusable empirical plots from the checked CSV tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import table
from study import OUT, QUALITIES, PASSES

FIG = OUT / "figures"
COLORS = ["#1162bf","#bb4916"]
NAMES = ["ResNet-18","DeiT-Tiny"]
KEYS = ["resnet","deit"]
INK = "#162c29"
plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","axes.spines.right":False,
                     "axes.spines.top":False,"axes.spines.left":False,"axes.edgecolor":"#bfc9c6",
                     "axes.labelcolor":INK,"axes.titlecolor":INK,"text.color":INK,
                     "xtick.color":INK,"ytick.color":INK,"axes.titleweight":"bold",
                     "axes.titlelocation":"left","axes.titlepad":12,"pdf.fonttype":42})


def finish(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=200,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dfe5e3",linewidth=.8)
    ax.tick_params(axis="both",length=0,pad=7)


def draw():
    FIG.mkdir(exist_ok=True)
    lookup = {(r["model"],r["condition"]):r for r in table("summary.csv") if r["group"]=="All"}
    def value(key,c,field):
        return float(lookup[key,c][field])
    ci = {(r["model"],r["contrast"]):r for r in table("contrasts.csv") if r["metric"]=="accuracy_change_pp"}
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
    for ax,p,title in zip(axes,[1,20],["After one save","After twenty saves"]):
        grid(ax)
        for k,key in enumerate(KEYS):
            ys=[value(key,"base","top1_pct")]+[value(key,f"q{q}_{p}","top1_pct") for q in QUALITIES]
            ax.plot(range(6),ys,["o-","s--"][k],lw=2.2,color=COLORS[k],label=NAMES[k])
        ax.set_xticks(range(6),["Ref."]+[f"Q{x}" for x in QUALITIES])
        ax.set_title(title)
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.legend(frameon=False,loc="lower left")
    limits = [ax.get_ylim() for ax in axes]
    for ax in axes:
        ax.set_ylim(min(l[0] for l in limits)-2,max(l[1] for l in limits)+1)
    finish(fig,"01_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.8),layout="constrained")
    for ax,contrast,title in zip(axes,["base_to_first","first_to_last"],
                                  ["Reference to first save","First to twentieth save"]):
        ax.axvline(0,color="#697975",lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e0e7e4")
        ax.tick_params(length=0,pad=6)
        xs=np.arange(5)
        for i,key in enumerate(KEYS):
            group=[ci[key,f"q{q}_{contrast}"] for q in QUALITIES]
            mid,lo,hi=[np.array([float(r[field]) for r in group]) for field in ("estimate","low95","high95")]
            ax.errorbar(mid,xs+.22*i-.11,xerr=[mid-lo,hi-mid],fmt=["o","s"][i],color=COLORS[i],
                        capsize=3,label=NAMES[i],lw=1.6)
        ax.set_yticks(xs,[f"Q{x}" for x in QUALITIES])
        ax.set_ylim(4.5,-.5)
        ax.set_title(title)
        ax.set_xlabel("Accuracy change (percentage points)")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    finish(fig,"02_paired_changes_95ci")
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.3),layout="constrained")
    for ax,key,name in zip(axes,KEYS,NAMES):
        grid(ax)
        for q,col,marker in zip(QUALITIES,["#235f97","#07877a","#7951ac","#be7314","#b53030"],"os^DP"):
            series=[value(key,f"q{q}_{p}","flip_first_pct") for p in PASSES]
            ax.plot(range(5),series,marker=marker,color=col,lw=2,label=f"Q{q}")
        ax.set_xticks(range(5),PASSES)
        ax.set_title(name)
        ax.set_xlabel("JPEG save number")
        ax.set_ylabel("Labels different from save 1 (%)")
    top=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(-.25,top*1.06)
    axes[1].legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
    finish(fig,"03_prediction_changes")
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout="constrained")
    for ax,model,field,label in zip(axes,["resnet","resnet","deit"],
                    ["mean_psnr_db","flip_base_pct","flip_base_pct"],
                    ["Mean PSNR vs. reference (dB)","ResNet-18 label changes (%)","DeiT-Tiny label changes (%)"]):
        grid(ax)
        for branch,name,col,style in zip(["q50","full","mixed"],["Q50 · 4:2:0","Q50 · 4:4:4","Q90 / Q50 · 4:2:0"],
                                          ["#1469b4","#087966","#b14a22"],["o-","s--","^:"]):
            ys = [value(model,f"{branch}_{p}",field) for p in (2,10,20)]
            ax.plot(range(3),ys,style,label=name,color=col,lw=2.2)
        ax.set_xticks(range(3),[2,10,20])
        ax.set_xlabel("JPEG save number")
        ax.set_title(label,fontsize=12)
    axes[1].legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,fontsize=9)
    finish(fig,"04_codec_controls")


if __name__=="__main__":
    draw()
