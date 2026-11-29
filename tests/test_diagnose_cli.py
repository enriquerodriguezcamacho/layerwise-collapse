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
    # El diagnóstico usa por defecto el rango centrado; el sin centrar se deja constante para
    # comprobar que no es el que se analiza.
    return pd.DataFrame({"model": model, "layer": LAYERS, "depth": LAYERS / 6,
                         "prompt_entropy": entropy, "effective_rank_centered": rank,
                         "effective_rank": 1.0})


def _grads(q: list[float], k: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"layer": LAYERS[1:], "depth": LAYERS[1:] / 6, "q": q, "k": k})


def _probe(accuracy: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"layer": LAYERS, "depth": LAYERS / 6, "accuracy": accuracy})


def _write_inputs() -> None:
    pd.concat([
        _metrics("step", [0.9, 0.8, 0.6, 0.4, 0.3, 0.35, 0.5], [10, 10, 10, 10, 2, 2, 2]),
        _metrics("ramp", [0.9, 0.7, 0.5, 0.45, 0.5, 0.6, 0.7], [10, 10, 8, 6, 4, 2, 2]),
    ]).to_csv("sweep.csv", index=False)
    _metrics("solo", [0.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [5] * 7).drop(
        columns="model").to_csv("solo.csv", index=False)
    # Como en Pythia-70M: Q cae con la profundidad y K crece.
    _grads([8, 8, 8, 1, 1, 1], [1, 2, 4, 8, 16, 32]).to_csv("grads_step.csv", index=False)
    _grads(list(3.0 ** -np.arange(6)), [1] * 6).to_csv("grads_ramp.csv", index=False)
    _probe([0.5, 0.6, 0.7, 0.8, 0.75, 0.7, 0.6]).to_csv("probe_step.csv", index=False)
    _probe([0.5, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45]).to_csv("probe_ramp.csv", index=False)


ARGS = [
    "diagnose.py", "--sweep", "sweep.csv", "--metrics", "solo", "solo.csv",
    "--grads", "step", "grads_step.csv", "--grads", "ramp", "grads_ramp.csv",
    "--probe", "step", "probe_step.csv", "--probe", "ramp", "probe_ramp.csv",
]


def test_cli_builds_summary_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_inputs()
    monkeypatch.setattr(sys, "argv", ARGS)
    diagnose.main()

    output = Path("results/diagnosis")
    table = pd.read_csv(output / "diagnosis.csv").set_index("model")
    assert list(table.index) == ["ramp", "solo", "step"]
    assert list(table.reset_index().columns) == diagnose.COLUMNS

    step, ramp, solo = table.loc["step"], table.loc["ramp"], table.loc["solo"]
    assert step["num_layers"] == 6
    assert (step["compression_layer"], ramp["compression_layer"], solo["compression_layer"]) == (4, 3, 1)
    assert step["compression_depth"] == pytest.approx(4 / 6)

    assert (step["rank_onset_layer"], step["rank_max_drop_layer"], step["rank_kind"]) == (4, 4, "abrupt")
    assert step["rank_concentration"] == pytest.approx(1.0)
    assert (ramp["rank_onset_layer"], ramp["rank_max_drop_layer"], ramp["rank_kind"]) == (2, 2, "gradual")
    assert ramp["rank_concentration"] == pytest.approx(0.25)
    assert ramp["rank_onset_depth"] == pytest.approx(2 / 6)
    assert solo["rank_kind"] == "none" and pd.isna(solo["rank_onset_layer"])
    assert (step["rank_recovery"], solo["rank_recovery"]) == (pytest.approx(0.2), pytest.approx(1.0))

    assert (step["grad_q_peak_layer"], step["grad_q_onset_layer"], step["grad_q_kind"]) == (1, 4, "abrupt")
    assert (step["grad_k_peak_layer"], step["grad_k_kind"]) == (6, "none")
    assert (ramp["grad_q_peak_layer"], ramp["grad_q_onset_layer"], ramp["grad_q_kind"]) == (1, 2, "gradual")
    assert ramp["grad_q_concentration"] == pytest.approx(1 / 5)
    assert ramp["grad_k_kind"] == "none"

    assert (step["best_probe_layer"], ramp["best_probe_layer"]) == (3, 1)
    assert step["probe_gap"] == pytest.approx(0.2)
    assert ramp["final_probe_accuracy"] == pytest.approx(0.45)
    assert solo[["grad_q_kind", "grad_k_kind", "best_probe_layer", "probe_gap"]].isna().all()

    markdown = (output / "diagnosis.md").read_text(encoding="utf-8")
    assert markdown.splitlines()[0] == "| | ramp | solo | step |"
    assert "| rank_kind | gradual | none | abrupt |" in markdown
    assert "| grad_q_kind | gradual | — | abrupt |" in markdown
    assert "| grad_k_kind | none | — | none |" in markdown


def test_cli_rejects_missing_rank_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _write_inputs()
    monkeypatch.setattr(sys, "argv", [*ARGS, "--rank-column", "no_existe"])
    with pytest.raises(SystemExit):
        diagnose.main()


def test_inconsistent_number_of_layers_is_rejected():
    metrics = _metrics("m", [0.5] * 7, [5] * 7)
    grads = _grads([1.0] * 6, [1.0] * 6).iloc[:-1]        # capas 1..5 frente a 0..6
    with pytest.raises(ValueError, match="número de capas"):
        diagnose.diagnose_model("m", metrics, grads)


def test_repeated_layers_are_rejected():
    metrics = pd.concat([_metrics("m", [0.5] * 7, [5] * 7)] * 2)
    with pytest.raises(ValueError, match="repetidas"):
        diagnose.diagnose_model("m", metrics)
