"""Pruebas de herencia de configuraciones de experimentos."""

from __future__ import annotations

from pathlib import Path

import pytest

from layercollapse.config import load_config, merge_configs


def test_merge_replaces_lists_and_preserves_unmodified_keys() -> None:
    base = {"model": {"name": "base", "dtype": "float32"}, "metrics": ["rank", "entropy"]}
    overrides = {"model": {"name": "child"}, "metrics": ["curvature"]}
    result = merge_configs(base, overrides)

    assert result == {"model": {"name": "child", "dtype": "float32"}, "metrics": ["curvature"]}
    result["model"]["dtype"] = "float64"
    result["metrics"].append("rank")
    assert base["model"]["dtype"] == "float32"
    assert overrides["metrics"] == ["curvature"]


def test_load_resolves_parent_relative_to_child(tmp_path: Path) -> None:
    (tmp_path / "default.yaml").write_text("runtime: {device: cpu, seed: 0}\n")
    models = tmp_path / "models"
    models.mkdir()
    child = models / "child.yaml"
    child.write_text("extends: ../default.yaml\nruntime: {seed: 5}\n")

    assert load_config(child) == {"runtime": {"device": "cpu", "seed": 5}}


def test_load_rejects_circular_inheritance(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("extends: config.yaml\n")

    with pytest.raises(ValueError, match="Herencia circular"):
        load_config(config)
