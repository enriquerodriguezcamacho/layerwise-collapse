"""Tabla de diagnóstico a partir de CSV sintéticos con capas conocidas."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import diagnose

LAYERS = np.arange(7)  # L = 6


def _metrics(model: str, entropy: list[float], rank: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"model": model, "layer": LAYERS, "depth": LAYERS / 6,
                         "prompt_entropy": entropy, "effective_rank": rank})


def _grads(norm: list[float]) -> pd.DataFrame:
    # q = 0.6 g y k = 0.8 g, así que sqrt(q^2 + k^2) = g.
    g = np.asarray(norm)
    return pd.DataFrame({"layer": LAYERS[1:], "depth": LAYERS[1:] / 6, "q": 0.6 * g, "k": 0.8 * g})


def _probe(accuracy: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"layer": LAYERS, "depth": LAYERS / 6, "accuracy": accuracy})


def test_cli_builds_summary_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pd.concat([
        _metrics("step", [0.9, 0.8, 0.6, 0.4, 0.3, 0.35, 0.5], [10, 10, 10, 10, 2, 2, 2]),
        _metrics("ramp", [0.9, 0.7, 0.5, 0.45, 0.5, 0.6, 0.7], [10, 10, 8, 6, 4, 2, 2]),
    ]).to_csv("sweep.csv", index=False)
    _metrics("solo", [0.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [5] * 7).drop(
        columns="model").to_csv("solo.csv", index=False)
    _grads([8, 8, 8, 1, 1, 1]).to_csv("grads_step.csv", index=False)
    _grads(list(3.0 ** -np.arange(6))).to_csv("grads_ramp.csv", index=False)  # exponencial
    _probe([0.5, 0.6, 0.7, 0.8, 0.75, 0.7, 0.6]).to_csv("probe_step.csv", index=False)
    _probe([0.5, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45]).to_csv("probe_ramp.csv", index=False)

    monkeypatch.setattr(sys, "argv", [
        "diagnose.py", "--sweep", "sweep.csv", "--metrics", "solo", "solo.csv",
        "--grads", "step", "grads_step.csv", "--grads", "ramp", "grads_ramp.csv",
        "--probe", "step", "probe_step.csv", "--probe", "ramp", "probe_ramp.csv",
    ])
    diagnose.main()

    output = Path("results/diagnosis")
    table = pd.read_csv(output / "diagnosis.csv").set_index("model")
    assert list(table.index) == ["ramp", "solo", "step"]

    step, ramp, solo = table.loc["step"], table.loc["ramp"], table.loc["solo"]
    assert step["num_layers"] == 6
    assert (step["compression_layer"], ramp["compression_layer"], solo["compression_layer"]) == (4, 3, 1)
    assert step["compression_depth"] == pytest.approx(4 / 6)

    assert (step["rank_onset_layer"], step["rank_kind"]) == (4, "abrupt")
    assert step["rank_concentration"] == pytest.approx(1.0)
    assert (ramp["rank_onset_layer"], ramp["rank_kind"]) == (2, "gradual")
    assert ramp["rank_concentration"] == pytest.approx(0.25)
    assert ramp["rank_onset_depth"] == pytest.approx(2 / 6)
    assert solo["rank_kind"] == "none" and pd.isna(solo["rank_onset_layer"])

    assert (step["grad_peak_layer"], step["grad_onset_layer"], step["grad_kind"]) == (1, 4, "abrupt")
    assert (ramp["grad_peak_layer"], ramp["grad_onset_layer"], ramp["grad_kind"]) == (1, 2, "gradual")
    assert ramp["grad_concentration"] == pytest.approx(1 / 5)

    assert (step["best_probe_layer"], ramp["best_probe_layer"]) == (3, 1)
    assert step["probe_gap"] == pytest.approx(0.2)
    assert ramp["final_probe_accuracy"] == pytest.approx(0.45)
    assert solo[["grad_kind", "best_probe_layer", "probe_gap"]].isna().all()

    markdown = (output / "diagnosis.md").read_text(encoding="utf-8")
    assert markdown.splitlines()[0] == "| | ramp | solo | step |"
    assert "| rank_kind | gradual | none | abrupt |" in markdown
    assert "| grad_kind | gradual | — | abrupt |" in markdown


def test_inconsistent_number_of_layers_is_rejected():
    metrics = _metrics("m", [0.5] * 7, [5] * 7)
    grads = _grads([1.0] * 6).iloc[:-1]        # capas 1..5 frente a 0..6
    with pytest.raises(ValueError, match="número de capas"):
        diagnose.diagnose_model("m", metrics, grads)


def test_repeated_layers_are_rejected():
    metrics = pd.concat([_metrics("m", [0.5] * 7, [5] * 7)] * 2)
    with pytest.raises(ValueError, match="repetidas"):
        diagnose.diagnose_model("m", metrics)
