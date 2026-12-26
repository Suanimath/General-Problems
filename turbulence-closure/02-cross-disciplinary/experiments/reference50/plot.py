"""Display individual paired scores and the two averaging orders without pooling clocks."""
import csv
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D

from audit import HERE, DATA
from paired import STARTS, LES

FONT = next((f for f in ("Noto Sans CJK SC","Noto Sans CJK JP","Microsoft Yahei","PingFang SC")
             if f in {family.name for family in font_manager.fontManager.ttflist}),None)
plt.rcParams.update({"font.family":FONT or "DejaVu Sans", "font.size":10,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
                     "axes.axisbelow":True,"text.color":"#15283B","axes.edgecolor":"#CBD7DC",
                     "axes.labelcolor":"#32495F","xtick.color":"#32495F","ytick.color":"#32495F",
                     "axes.unicode_minus":False})
COLORS = ("#377EB8","#B4562B","#008978")


def text(cn,en):
    return cn if FONT else en


def scores():
    w = list(csv.DictReader((DATA/"window.csv").read_text().splitlines()))
    d = list(csv.DictReader((DATA/"distances.csv").read_text().splitlines()))
    individual = {(int(r["frame"]),r["method"]):r for r in w if r["frame"]!="all"}
    pooled = {(r["aggregation"],r["method"]):r for r in d}
    fig,axes=plt.subplots(1,2,figsize=(11,5.8),sharey=True)
    fig.subplots_adjust(left=.112,bottom=.146,right=.970,top=.746,wspace=.10)
    fig.text(.5,.94,text("同初值长期平均谱的相对误差","Relative errors of long-time mean spectra"),
             ha="center",fontsize=16,weight="bold")
    fig.text(.5,.882,text("Case 1  /  时间 25 至 50  /  第 1–64 壳  /  越低越好",
                          "Case 1  /  time 25 to 50  /  shells 1–64  /  lower is better"),
             ha="center",color="#415D73")
    groups = [text(f"起点 {i}",f"Start {i}") for i in STARTS]+[
        text("先求误差再平均","Mean of errors"),text("先平均谱再求误差","Error of mean spectra")]
    colors = [*COLORS,"#142738","#9049A6"]
    marks = ["o","^","s","D","X"]
    handles = [Line2D([],[],marker=m,linestyle="none",color=c,label=label,markersize=7)
               for c,m,label in zip(colors,marks,groups,strict=True)]
    fig.legend(handles=handles,loc="center",ncol=5,frameon=False,bbox_to_anchor=(.5,.819),
               columnspacing=1.6,handletextpad=.25)
    for ax,key,title in zip(axes,("E","Z"),(text("动能谱","Energy spectrum"),
                                             text("拟涡能谱","Enstrophy spectrum")),strict=True):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
        ax.set_facecolor("#F8FAFC")
        ax.set_yticks([3,2,1,0],["NGM4","NGM6",text("反滤波","Visible"),"band"])
        ax.set_ylim(-.48,3.48)
        ax.grid(axis="x",lw=.55,color="#D1DCE6")
        ax.tick_params(length=0,pad=6)
        maximum=0.
        for i,name in enumerate(LES):
            point=[float(individual[j,name][key]) for j in STARTS]
            avgs=[float(pooled[a,name][key]) for a in ("mean_distance","distance_of_means")]
            maximum=max(maximum,*point,*avgs)
            ax.hlines(3-i+.14,min(point),max(point),lw=1,color="#94A5B4",zorder=1)
            for x,y,color,m in zip(point+avgs,[.14,.14,.14,-.095,-.252],colors,marks,strict=True):
                ax.scatter(x,3-i+y,marker=m,color=color,edgecolor="white",lw=.65,s=66,zorder=3)
            if i:
                ax.axhline(3-i+.5,color="white",lw=3,zorder=1)
        ax.set_xlim(0,maximum*1.12)
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=0))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.set_xlabel(text("相对二范数误差","Relative Euclidean error"))
    fig.savefig(HERE/"paired.png",dpi=170,facecolor="white")
    plt.close(fig)


def paths():
    fig,axes = plt.subplots(2,2,figsize=(11,6.8))
    fig.subplots_adjust(left=.09,bottom=.106,right=.976,top=.796,hspace=.44,wspace=.22)
    fig.text(.5,.945,text("三条细参考的过滤场统计","Filtered statistics of three DNS references"),
             ha="center",weight="bold",fontsize=16)
    fig.text(.5,.894,text("每 0.25 采样一次  /  阴影为共同平均窗口",
                          "Sample interval 0.25  /  shaded region is the comparison window"),
             ha="center",color="#415D73")
    sources = [json.loads((DATA/f"{j:02d}-dns.json").read_text()) for j in STARTS]
    for ax,(key,cn,en) in zip(axes.ravel(),(("energy","动能","Energy"),
                                           ("enstrophy","拟涡能","Enstrophy"),
                                           ("z_hi","高壳拟涡能占比","Enstrophy fraction in shells 33+"),
                                           ("flatness","涡量峰度","Vorticity flatness")),strict=True):
        ax.set_facecolor("#F8FAFC")
        ax.axvspan(25,50,color="#E3EBF2",lw=0)
        ax.grid(axis="y",color="#D3DFE8",lw=.6)
        ax.tick_params(length=0,pad=5)
        ax.set_title(text(cn,en),loc="left",fontsize=11,weight="bold")
        if key=="z_hi":
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=1))
        for j,color,source in zip(STARTS,COLORS,sources,strict=True):
            t = [r["t"] for r in source["trace"]]
            line = [r["filtered"][key] for r in source["trace"]]
            ax.plot(t,line,color=color,lw=1.1,label=text(f"起点 {j}",f"Start {j}"))
        ax.set_xlim(0,50)
        ax.set_xticks([0,10,20,25,30,40,50])
        ax.set_xlabel(text("时间","Time"))
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,ncol=3,loc="center",bbox_to_anchor=(.5,.846))
    fig.savefig(HERE/"paths.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    scores()
    paths()
