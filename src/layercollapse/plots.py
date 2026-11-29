"""Figuras de métricas y rendimiento downstream por profundidad."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure


def plot_metric(metrics: pd.DataFrame, probes: pd.DataFrame, metric: str) -> Figure:
    """Dibuja la media y, si hay varios prompts, una desviación estándar a cada lado.

    La accuracy de test usa el eje derecho y el color del modelo correspondiente.
    """
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    accuracy_axis = axis.twinx()
    handles = []
    for index, (model, rows) in enumerate(metrics.groupby("model")):
        color = f"C{index % 10}"
        values = rows.groupby("depth")[metric].agg(["mean", "std"]).dropna(subset=["mean"])
        if values.empty:
            continue
        depth = values.index.to_numpy(dtype=float)
        mean = values["mean"].to_numpy(dtype=float)
        std = values["std"].to_numpy(dtype=float)
        line, = axis.plot(depth, mean, color=color, label=model)
        handles.append(line)
        axis.fill_between(depth, mean - std, mean + std, color=color, alpha=0.18)

        probe = probes.loc[probes["model"] == model].sort_values("depth")
        if not probe.empty:
            accuracy_axis.plot(probe["depth"], probe["accuracy"], "--", color=color)

    axis.set(xlim=(0, 1), xlabel="Profundidad normalizada", ylabel=metric)
    accuracy_axis.set(ylim=(0, 1), ylabel="Accuracy de test (línea discontinua)")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(handles=handles, frameon=False)
    return figure
