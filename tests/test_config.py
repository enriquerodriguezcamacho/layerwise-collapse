"""Pruebas de herencia de configuraciones de experimentos."""

from __future__ import annotations

from pathlib import Path

import pytest

from layercollapse.config import load_config, merge_configs


@pytest.mark.parametrize(
    ("stem", "name", "family", "batch_size"),
    [
        ("pythia-1.4b", "EleutherAI/pythia-1.4b", "pythia", 4),
        ("pythia-2.8b", "EleutherAI/pythia-2.8b", "pythia", 2),
        ("llama-3-8b", "meta-llama/Meta-Llama-3-8B", "llama", 1),
    ],
)
def test_load_dgx_config(stem: str, name: str, family: str, batch_size: int) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(configs / "models" / f"{stem}.yaml")
    defaults = load_config(configs / "default.yaml")

    assert cfg["model"] == {
        "name": name, "family": family, "revision": "main", "dtype": "bfloat16",
        "final_layer": "pre_norm",
    }
    assert cfg["runtime"] == {"device": "cuda", "batch_size": batch_size, "seed": 0}
    assert cfg["output"] == {"dir": f"results/{stem}", "save_representations": False}
    assert cfg["data"] == defaults["data"]
    assert cfg["metrics"] == defaults["metrics"]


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
