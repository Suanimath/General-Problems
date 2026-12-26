"""Optional chart from the archived CSV files, no solver required."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "font.size": 11, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.edgecolor": "#96a5b4",
                     "axes.labelcolor": "#273d52", "text.color": "#1a3248",
                     "xtick.color": "#425d76", "ytick.color": "#425d76",
                     "legend.frameon": False, "axes.titleweight": "bold",
                     "axes.titlepad": 11, "axes.titlesize": 14})


def rows(name):
    with (ROOT/"data"/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.35), layout="constrained")
fig.set_constrained_layout_pads(w_pad=.13, h_pad=.1, wspace=.07)
blue, copper, teal = "#195ca5", "#c26322", "#0d8373"
for ax in (left, right):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4eb", lw=.8)
weak = {(row["model"], int(row["b"])): float(row["err5"])
        for row in rows("weak") if row["j"] == "1"}
b = range(8, 13)
for name, label, color, style in [("low", "NGM4 / NGM6", copper, "o-"),
                                  ("static", "静态消去", teal, "x--"),
                                  ("A1", "两通道 (A1)", blue, "s-")]:
    left.semilogy(b, [weak[name, k] for k in b], style, color=color,
                  lw=1.8, markersize=5, label=label)
left.set_title("弱激励下，两通道误差降得更快", loc="left")
left.set_xticks(list(b), [f"$2^{{-{i}}}$" for i in b])
left.set_xlabel(r"激励振幅 $\varepsilon$     ($\Omega=1.35$)")
left.set_ylabel("第 5 壳过滤动能的绝对误差")
left.set_yticks(10.**np.arange(-24, -10, 3))
left.legend(loc="lower left", fontsize=10)
right.set_title("振幅增大后，优势取决于频率", loc="left")
large = {(r["model"], int(r["j"])): float(r["err_pair"]) for r in rows("large")
         if float(r["eps"]) == 2.}
j = np.arange(4)
for name, shift, label, color in [("A1", -.18, "两通道 (A1)", blue),
                                  ("minus", .18, "只留 $p-r$", teal)]:
    bars = right.bar(j+shift, [large[name, i] for i in j], .34, color=color, label=label)
    right.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
right.set_ylim(0, .441)
right.set_xticks(j, [f"{1.35*np.sqrt(i):.3f}" for i in j])
right.set_xlabel(r"角频率 $\Omega$     ($\varepsilon=2$)")
right.set_ylabel("第 5、10 壳过滤动能的欧氏误差")
right.legend(loc="upper left", fontsize=10)
fig.savefig(ROOT/"comparison.png", dpi=150)
