"""Plot the fully audited holdout tables only. No DNS files or field caches required."""
import csv
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent/"holdout"
TABLES = OUT/"tables"
METHODS = ("ngm4", "ngm6", "visible", "band")
COLORS = ("#356491", "#8467AA", "#BE641F", "#007A66")
MARKERS = ("o", "s", "^", "D")
FONT = next((x for x in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft Yahei", "PingFang SC")
             if x in {f.name for f in font_manager.fontManager.ttflist}), None)

plt.rcParams.update({"font.family":FONT or "DejaVu Sans", "font.size":10,
                     "axes.labelcolor":"#35414C", "text.color":"#172636",
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.spines.left":False, "axes.edgecolor":"#C8D1D8",
                     "axes.axisbelow":True, "xtick.color":"#35414C", "ytick.color":"#35414C",
                     "axes.unicode_minus":False})


def lang(cn, en):
    return cn if FONT else en


def read(name):
    with (TABLES/name).open() as f:
        return list(csv.DictReader(f))


def guide(fig, y):
    names = ("NGM4", "NGM6", lang("反滤波", "Visible"), "band")
    handles = [Line2D([0],[0], color=c, marker=m, linestyle="", label=name, markersize=6)
               for c, m, name in zip(COLORS, MARKERS, names)]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, y), ncol=4,
               frameon=False, handletextpad=.2, columnspacing=2)


def style(ax):
    ax.grid(axis="y", color="#DCE4EB", lw=.65)
    ax.tick_params(length=0, pad=5)
    ax.set_facecolor("#FAFBFC")


def paired(rows):
    data = {(r["regime"], r["method"], int(r["frame"])): 1e6*float(r["mean_E"]) for r in rows}
    low, high = min(data.values()), max(data.values())
    split = all(r["backend"]==("cpu" if int(r["frame"])<12 else "gpu") for r in rows)
    assert low > 0
    fig, axes = plt.subplots(2, 1, figsize=(11,6.8), sharey=True)
    fig.subplots_adjust(left=.093, bottom=.106, right=.977, top=.805, hspace=.39)
    fig.text(.50,.955,lang("Case 1   ·   窗口平均动能谱的相对误差", "Case 1   ·   Relative error in the time-mean energy spectrum"),
             weight="bold", fontsize=16, ha="center")
    fig.text(.50,.906,lang("20 个同初值比较   /   0 至 0.25   /   波数壳 1 至 64   /   越低越好",
                           "20 paired starts   /   t = 0 to 0.25   /   shells 1 to 64   /   lower is better"),
             fontsize=10, ha="center",color="#46576A")
    guide(fig,.859)
    x = range(20)
    for ax, label, subtitle in zip(axes, ("main","work"),
                                   (lang("相同步长和步数", "Same time step and step count"),
                                    lang("相同名义变换预算", "Matched nominal FFT work"))):
        style(ax)
        ax.text(.01,.96, subtitle, transform=ax.transAxes, ha="left",va="top",fontsize=10,
                color="#334660",weight="bold")
        if high/low > 8:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1,2,5),numticks=12))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_:f"{y:g}"))
            ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.set_ylim(low*.75, high*1.95)
        else:
            ax.set_ylim(0,high*1.27)
        for i in x:
            vals = [data[label,m,i] for m in METHODS]
            ax.vlines(i,min(vals),max(vals), lw=.75,color="#CCD6DF",zorder=1)
        for j,(m,c,marker) in enumerate(zip(METHODS,COLORS,MARKERS)):
            ax.scatter([i+(j-1.5)*.115 for i in x], [data[label,m,i] for i in x], s=36,
                       color=c, marker=marker, lw=.6, edgecolor="white", zorder=4)
        if split:
            ax.axvline(11.5,color="#7C8EA1",ls=(0,(2.5,3)),lw=.85,zorder=2)
        ax.set_xlim(-.55,19.55)
        ax.set_xticks(list(x))
        ax.set_ylabel(lang(r"误差  ($\times10^{-6}$)",r"Error  ($\times10^{-6}$)"))
    label = lang("公开测试帧编号", "Public test-frame index")
    axes[-1].set_xlabel(label + ("    ·    0–11  CPU    /    12–19  GPU" if split else ""))
    fig.savefig(OUT/"paired.png",dpi=175, facecolor="white")
    plt.close(fig)


def times(rows):
    data = {(r["method"], int(r["frame"]), round(float(r["t"]), 2)):r
            for r in rows if r["regime"]=="main"}
    times = [.05,.10,.15,.20,.25]
    fig, axes = plt.subplots(2, 2, figsize=(11,7.2))
    fig.subplots_adjust(left=.083, bottom=.095, right=.974, top=.777, hspace=.438, wspace=.19)
    fig.text(.50,.945,lang("同一步长下的瞬时误差", "Instantaneous errors at the common time step"),
             weight="bold", fontsize=16, ha="center")
    fig.text(.50,.898,lang("每个时刻取 20 帧的相对误差算术平均   /   模型的起点相同",
                           "Mean relative error over 20 paired starts at each time   /   identical initial fields"),
             fontsize=10, ha="center",color="#46576A")
    guide(fig,.85)
    for ax,(key,cn,en) in zip(axes.flat,(("relative_spectrum_E","动能谱","Energy spectrum"),
                                         ("relative_spectrum_Z","拟涡能谱","Enstrophy spectrum"),
                                         ("velocity","速度场","Velocity"),
                                         ("vorticity","涡量场","Vorticity"))):
        style(ax)
        means = {m:[st.fmean(float(data[m,i,t][key]) for i in range(20)) for t in times]
                 for m in METHODS}
        scale = max(abs(y) for by_method in means.values() for y in by_method)
        power = int(math.floor(math.log10(scale)))
        for m,c,marker in zip(METHODS,COLORS,MARKERS):
            vals = [x/10**power for x in means[m]]
            ax.plot(times,vals, color=c, marker=marker, markersize=5.5, lw=1.5, mew=.5, mec="white")
        ax.set_title(lang(cn,en)+"   "+r"($\times10^{"+str(power)+r"}$)", loc="left",fontsize=11)
        ax.set_ylim(bottom=0)
        ax.set_xticks(times)
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.set_xlabel(lang("时间", "Time"))
    fig.savefig(OUT/"times.png",dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    source = read("frames.csv")
    if len(source)!=160 or any(r["ok"]!="1" for r in source):
        raise SystemExit("Charts require complete paired results for all 20 frames")
    paired(source)
    times(read("errors_over_time.csv"))
