"""Figura de la mitigación: entropía (sin centrar) por capa al final de cada variante."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd

for _f in ("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf",):
    fm.fontManager.addfont(_f)
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist
                          if f.name != "Latin Modern Roman" or "lmroman10-" in f.fname]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
R = Path(sys.argv[1]) / "results/today"
def ent(run, step):
    l = pd.read_csv(R / run / "layer_metrics.csv")
    return l[l.step == step].sort_values("layer")
series = [("Modelo de partida", "train_baseline_cpu", 0, "#9c9c9c", "o", "--"),
          ("Línea base", "train_baseline_cpu", 300, "#257de0", "o", "-"),
          (r"Regularizador $\lambda=0{,}1$", "train_entropy_reg_cpu", 300, "#1baf7a", "^", "-"),
          (r"Regularizador $\lambda=10$", "train_entropy_reg_l10_cpu", 300, "#f47230", "s", "-")]
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharex=True)
for name, run, step, c, mk, ls in series:
    d = ent(run, step)
    for ax, col in zip(axes, ["prompt_entropy", "effective_rank"]):
        ax.plot(d.layer, d[col], color=c, marker=mk, linestyle=ls, linewidth=1.5, markersize=3.5,
                markeredgecolor="white", markeredgewidth=0.5, label=name, zorder=3)
axes[0].set_title("Entropía matricial sin centrar", loc="left", fontsize=9.5, pad=4)
axes[1].set_title("Rango efectivo sin centrar", loc="left", fontsize=9.5, pad=4)
for ax in axes: ax.set_xlabel("Capa"); ax.set_xticks(range(7))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.1))
fig.tight_layout(w_pad=2)
fig.savefig(sys.argv[2])
