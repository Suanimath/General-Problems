"""Plots from verified archives only, no unrecorded interpolation or extrapolation."""
import argparse

import numpy as np

from inspect_records import HERE, DATA, PROBE, verify, read, load_archive, require
import audit as ab2
import plot as charts
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

text = charts.text
OLD,NEW,GRID = "#AD4626","#007A70","#D6E1E5"


def failure():
    ab2.verify("00-dns")
    verify(PROBE)
    first = read(ab2.DATA/"00-dns.json")
    second,_,values = load_archive(PROBE)
    with np.load(ab2.DATA/"00-dns.npz",allow_pickle=False) as f:
        old = f["native_spectra"][-1,1]
    j = len(first["trace"])-1
    last = first["trace"][-1]
    t_end = last["t"]
    t_fail = first["attempted"]*first["dt"]
    require(t_end==second["trace"][j]["t"]==11.25 and t_fail==11.289375 and
            first["trace"][0]["native_id"]==second["trace"][0]["native_id"],"wrong matched path")
    require(second["status"]=="complete" and first["status"]!="complete","wrong outcome")
    raw = second["trace"][j]
    new = values["native_spectra"][j,1]
    colors = [OLD,NEW]
    labels = [text("AB2   步长 0.000125","AB2   step 0.000125"),
              text("RK4   步长 0.0005","RK4   step 0.0005")]
    fig = plt.figure(figsize=(11,7.25))
    axes = [fig.add_axes(z) for z in ([.10,.563,.862,.277],[.10,.113,.475,.274],
                                      [.694,.113,.268,.274])]
    fig.text(.1,.945,text("粗场掩盖了原生高波数的失稳","A high-wavenumber instability hidden by filtering"),
             size=16,weight="bold")
    fig.text(.1,.902,text("Case 1   起点 0    /    每 0.25 采样    /    对比时刻 T = 11.25",
                           "Case 1   start 0   /   sampled every 0.25   /   comparison at T = 11.25"),
             color="#546E80",size=10)
    handles = [Line2D([],[],color=c,lw=2.5,label=l,ls='-' if c==OLD else '--') for c,l in zip(colors,labels)]
    fig.legend(handles=handles,frameon=False,loc="center right",bbox_to_anchor=(.97,.933))
    for ax in axes:
        ax.set_facecolor("#F8FAFB")
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="y",color=GRID,lw=.7)
    ax = axes[0]
    title = text("原生外带的拟涡能占比","Enstrophy in the native outer band")
    ax.set_title(title,loc="left",fontsize=11,weight="bold",pad=8)
    for log,c,style in zip((first,second),colors,("-","--")):
        t = [r["t"] for r in log["trace"]]
        y = [r["native"]["outer_Z_fraction"]*100 for r in log["trace"]]
        ax.semilogy(t,y,lw=1.65,color=c,ls=style)
        ax.scatter([t[-1]],[y[-1]],s=25,c=c,edgecolor="white",lw=.5,zorder=4)
    ax.set_xlim(0,12.2)
    ax.set_ylim(3e-4,250)
    ax.set_yticks([.001,.01,.1,1,10,100],["0.001%","0.01%","0.1%","1%","10%","100%"])
    ax.axvline(t_fail,ls=(0,(2,2)),color=OLD,lw=1)
    ax.set_xticks(range(0,13,2))
    ax.set_xlabel(text("时间","Time"))
    share = 100*last["native"]["outer_Z_fraction"]
    ax.text(t_end-.16,share,text(f"AB2  {share:.1f}%","AB2  %.1f%%"%share),
            color=OLD,ha="right",va="center",weight="bold",fontsize=9)
    ax.text(t_end-.16,7,text("首个失效步  90 315","First failure at step 90,315"),
            color=OLD,ha="right",size=9)
    ax = axes[1]
    ax.set_title(text("原生拟涡能谱的高频部分","Native high-shell enstrophy spectrum"),
                 loc="left",fontsize=11,weight="bold",pad=8)
    for z,c,style in zip((old,new),colors,("-","--")):
        sel = (np.arange(len(z))>=250)&(z>0)
        ax.semilogy(np.flatnonzero(sel),z[sel],lw=1.6,color=c,ls=style)
    ax.set_xlim(250,730)
    ax.set_xticks([250,350,450,550,650,724])
    ax.set_xlabel(text("径向壳号","Radial shell"))
    ax.set_ylabel(text("壳拟涡能","Enstrophy"))
    ax = axes[2]
    ax.set_title(text("过滤前后的拟涡能","Enstrophy before and after filtering"),
                 loc="left",fontsize=11,weight="bold",pad=8)
    for j,(r,c) in enumerate(zip((last,raw),colors)):
        x = np.arange(2)+.18*(2*j-1)
        y = [r["native"]["enstrophy"],r["filtered"]["enstrophy"]]
        ax.bar(x,y,width=.318,color=c,zorder=2)
        for a,b in zip(x,y):
            ax.text(a,b+2.1,f"{b:.2f}",ha="center",va="bottom",size=8.4,color=c)
    ax.set_ylim(0,160)
    ax.set_yticks([0,40,80,120,160])
    ax.set_xticks([0,1],[text("原生 1024²","Native 1024²"),text("过滤 128²","Filtered 128²")])
    fig.savefig(HERE/"failure.png",dpi=165,facecolor="white")
    plt.close(fig)


def long():
    for i in (0,9,19):
        require(verify(f"{i:02d}-dns")["status"]=="complete","need three trajectories")
    require((DATA/"long_sources.json").exists(),"run long_scores.py first")
    charts.HERE,charts.DATA = HERE,DATA
    charts.scores()
    charts.paths()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--long",action="store_true")
    args = p.parse_args()
    failure()
    if args.long:
        long()
