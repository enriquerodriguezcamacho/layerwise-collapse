"""Prueba de generación de figuras a partir de los CSV de los experimentos."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from scripts import make_figures


def test_make_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({
        "model": ["a", "a", "b", "b"],
        "layer": [0, 1, 0, 1],
        "depth": [0.0, 1.0, 0.0, 1.0],
        "params": [10, 10, 20, 20],
        "prompt_entropy": [2.0, 4.0, 1.0, 3.0],
        "dataset_entropy": [3.0, 2.0, 4.0, 3.0],
    }).to_csv("sweep.csv", index=False)
    pd.DataFrame({
        "prompt": [0, 1, 0, 1],
        "layer": [0, 0, 1, 1],
        "depth": [0.0, 0.0, 1.0, 1.0],
        "prompt_entropy": [1.0, 3.0, 3.0, 5.0],
    }).to_csv("prompts.csv", index=False)
    pd.DataFrame({
        "layer": [1, 0],
        "depth": [1.0, 0.0],
        "accuracy": [0.8, 0.6],
        "val_accuracy": [0.9, 0.7],
    }).to_csv("probe.csv", index=False)

    plot_metric = make_figures.plot_metric

    def check_plot(metrics: pd.DataFrame, probes: pd.DataFrame, metric: str) -> Figure:
        figure = plot_metric(metrics, probes, metric)
        axis, accuracy_axis = figure.axes
        assert [line.get_label() for line in axis.lines] == ["a", "b"]
        accuracy, = accuracy_axis.lines
        np.testing.assert_allclose(accuracy.get_ydata(), [0.6, 0.8])
        assert accuracy.get_color() == axis.lines[0].get_color()
        if metric == "prompt_entropy":
            np.testing.assert_allclose(axis.lines[0].get_ydata(), [2.0, 4.0])
            vertices = axis.collections[0].get_paths()[0].vertices
            np.testing.assert_allclose(
                np.unique(vertices[vertices[:, 0] == 0, 1]),
                [2 - np.sqrt(2), 2 + np.sqrt(2)],
            )
        else:
            np.testing.assert_allclose(axis.lines[0].get_ydata(), [3.0, 2.0])
        return figure

    monkeypatch.setattr(make_figures, "plot_metric", check_plot)
    monkeypatch.setattr(sys, "argv", [
        "make_figures.py", "--sweep", "sweep.csv", "--probe", "a", "probe.csv",
        "--prompts", "a", "prompts.csv",
    ])
    make_figures.main()

    output = Path("results/figures")
    assert {path.name for path in output.iterdir()} == {
        "prompt_entropy.png", "prompt_entropy.pdf", "dataset_entropy.png", "dataset_entropy.pdf",
    }
    for path in output.iterdir():
        signature = b"%PDF" if path.suffix == ".pdf" else b"\x89PNG"
        assert path.read_bytes().startswith(signature)
