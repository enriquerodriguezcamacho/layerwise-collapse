"""Prueba de la evolución durante el entrenamiento con revisiones simuladas por modelos tiny."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import build_tiny_model
from layercollapse.checkpoints import DEFAULT_REVISIONS, parse_step
from layercollapse.config import load_config
from scripts import extract_metrics, training_dynamics

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("revision, step", [("step0", 0), ("step1000", 1000), ("step143000", 143000)])
def test_parse_step(revision: str, step: int) -> None:
    assert parse_step(revision) == step
    assert isinstance(parse_step(revision), int)


@pytest.mark.parametrize("revision", ["main", "step", "step-1", "step1k", "1000"])
def test_parse_step_rejects_non_step_revisions(revision: str) -> None:
    with pytest.raises(ValueError):
        parse_step(revision)


def test_default_revisions_are_log_spaced() -> None:
    steps = [parse_step(r) for r in DEFAULT_REVISIONS]
    assert steps[0] == 0 and steps[-1] == 143000
    assert steps == sorted(set(steps))
    # Entre checkpoints consecutivos (salvo el 0 y el final) el paso como mucho se duplica.
    ratios = [b / a for a, b in zip(steps[1:-1], steps[2:-1])]
    assert all(1 < r <= 2 for r in ratios)
    # Solo existen potencias de 2 hasta 512 y múltiplos de 1000.
    assert all(s <= 512 or s % 1000 == 0 for s in steps)
    config = load_config(ROOT / "configs/training_dynamics/pythia-160m.yaml")
    assert training_dynamics.configured_revisions(config) == list(DEFAULT_REVISIONS)


def test_training_dynamics_with_simulated_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_tokenizer,
) -> None:
    seeds = {"step1000": 1, "step10": 2}
    loaded = []

    def fake_load_model(name, revision, dtype, device, *, final_layer):
        assert final_layer == "post_norm"
        loaded.append(revision)
        return build_tiny_model("gpt_neox", seed=seeds[revision]), tiny_tokenizer, "cpu"

    monkeypatch.setattr(extract_metrics, "load_model", fake_load_model)
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: ["Hola", "Capa a capa"])
    output = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32", "family": "pythia",
                  "final_layer": "post_norm"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 2, "max_length": 16},
        "metrics": {"compute": ["prompt_entropy", "dataset_entropy"], "alpha": 1.0},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 2},
        "output": {"dir": str(output)},
        "training_dynamics": {"revisions": list(seeds)},
    }))
    monkeypatch.setattr(sys, "argv", ["training_dynamics.py", "--config", str(config)])

    training_dynamics.main()

    assert loaded == list(seeds)
    df = pd.read_csv(output / "training_dynamics.csv")
    assert list(df.columns[:4]) == ["revision", "step", "layer", "depth"]
    # Ordenado por paso de entrenamiento, no por el orden de la config.
    assert df["revision"].tolist() == ["step10"] * 3 + ["step1000"] * 3
    assert df["step"].tolist() == [10] * 3 + [1000] * 3
    assert df["step"].dtype.kind == "i"
    assert df["layer"].tolist() == [0, 1, 2] * 2
    assert df["depth"].tolist() == [0, 0.5, 1] * 2
    assert (df["family"] == "pythia").all()
    for revision in seeds:
        per_layer = pd.read_csv(output / revision / "metrics_per_layer.csv")
        rows = df[df["revision"] == revision].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[per_layer.columns], per_layer)
    # Las capas tras los embeddings dependen de los pesos: semillas distintas, métricas distintas.
    early, late = (df[df["revision"] == r]["prompt_entropy"].to_numpy() for r in ("step10", "step1000"))
    assert (abs(early[1:] - late[1:]) > 1e-6).all()


def test_configured_revisions_validates() -> None:
    with pytest.raises(ValueError):
        training_dynamics.configured_revisions({"training_dynamics": {"revisions": ["main"]}})
    with pytest.raises(ValueError):
        training_dynamics.configured_revisions(
            {"training_dynamics": {"revisions": ["step1", "step1"]}}
        )
    assert training_dynamics.configured_revisions({}) == list(DEFAULT_REVISIONS)
