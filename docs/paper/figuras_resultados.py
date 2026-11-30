"""Figuras del paper con Pythia-70M y Pythia-160M a partir de docs/resultados/.

Uso: python figuras2.py <repo> <salida>
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

for _f in ("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf",
           "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-bold.otf"):
    fm.fontManager.addfont(_f)
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist
                          if f.name != "Latin Modern Roman" or "lmroman10-" in f.fname]

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RES = REPO / "docs/resultados"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def read_table(path: Path) -> dict[str, list[float]]:
    rows = [l for l in path.read_text().splitlines() if l.startswith("|")]
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    cols: dict[str, list[float]] = {h: [] for h in head}
    for r in rows[2:]:
        for h, c in zip(head, r.strip("|").split("|")):
            cols[h].append(float(c))
    return cols


# Pythia-70M: métricas de #42 + rango centrado (mismo run de prompts) ; Pythia-160M completo.
m70 = read_table(RES / "pythia-70m/metricas_por_capa.md")
c70 = read_table(RES / "pythia-70m-centrado/metricas_por_capa.md")
m70["effective_rank_centered"] = c70["effective_rank_centered"]
d70 = read_table(RES / "pythia-70m/dispersion_por_capa.md")
d70c = read_table(RES / "pythia-70m-centrado/dispersion_por_capa.md")
for k in ("effective_rank_centered_mean", "effective_rank_centered_std"):
    d70[k] = d70c[k]
p70 = read_table(RES / "pythia-70m/probing_por_capa.md")
g70 = read_table(RES / "pythia-70m/gradientes_por_capa.md")

m160 = read_table(RES / "pythia-160m/metricas_por_capa.md")
d160 = read_table(RES / "pythia-160m/dispersion_por_capa.md")
p160 = read_table(RES / "pythia-160m/probing_por_capa.md")
g160 = read_table(RES / "pythia-160m/gradientes_por_capa.md")

MODELS = [("Pythia-70M", BLUE, "o", m70, d70, p70, g70),
          ("Pythia-160M", ORANGE, "s", m160, d160, p160, g160)]

panels = [
    ("prompt_entropy", "Entropía de prompt", True),
    ("effective_rank", "Rango efectivo (sin centrar)", True),
    ("effective_rank_centered", "Rango efectivo centrado", True),
    ("curvature", "Curvatura (rad)", True),
    ("dataset_entropy", "Entropía de dataset", False),
    ("infonce", "InfoNCE", False),
    ("lidar", "LiDAR", False),
    ("dime", "DiME (nats)", False),
    ("probe", "Probing SST-2 (% acierto)", False),
]
fig, axes = plt.subplots(3, 3, figsize=(6.4, 5.6), sharex=True)
for ax, (key, title, band) in zip(axes.flat, panels):
    for name, color, mk, m, d, p, _ in MODELS:
        if key == "probe":
            x, y = p["depth"], [100 * a for a in p["accuracy"]]
        else:
            x, y = m["depth"], m[key]
        if band:
            mu, sd = d[f"{key}_mean"], d[f"{key}_std"]
            ax.fill_between(x, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)],
                            color=color, alpha=0.12, linewidth=0)
        ax.plot(x, y, color=color, linewidth=1.5, marker=mk, markersize=2.8,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    ax.set_title(title, loc="left", color=INK, pad=4)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1])
handles = [Line2D([], [], color=c, marker=mk, linewidth=1.5, markersize=4, label=n)
           for n, c, mk, *_ in MODELS]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 1.025))
fig.supxlabel("Profundidad normalizada $l/L$", fontsize=8.5, color=INK, y=0.01)
fig.tight_layout(h_pad=1.1, w_pad=1.2, rect=(0, 0.02, 1, 0.98))
fig.savefig(OUT / "metricas_por_capa_2modelos.pdf")
plt.close(fig)

# Gradientes: dos paneles (W_Q y W_K), un color por modelo.
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), sharex=True)
for ax, key, title in ((axes[0], "q", r"$\|\partial\mathcal{L}/\partial W_Q\|_F$"),
                       (axes[1], "k", r"$\|\partial\mathcal{L}/\partial W_K\|_F$")):
    for name, color, mk, *_, g in MODELS:
        ax.plot(g["depth"], g[key], color=color, linewidth=1.5, marker=mk, markersize=3,
                markeredgecolor="white", markeredgewidth=0.5, label=name, zorder=3)
    if key == "k":
        ax.set_yscale("log")
    ax.set_title(title + (" (escala log)" if key == "k" else ""), loc="left", color=INK, pad=4)
    ax.set_xlabel("Profundidad normalizada $l/L$")
fig.legend(handles=[Line2D([], [], color=c, marker=mk, linewidth=1.5, markersize=4, label=n)
                    for n, c, mk, *_ in MODELS], loc="upper center", ncol=2, frameon=False,
           fontsize=8, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(w_pad=2)
fig.savefig(OUT / "gradientes_qk_2modelos.pdf")
plt.close(fig)
print("ok")
