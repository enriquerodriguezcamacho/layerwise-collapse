"""Tests del probing lineal por capa y del CLI ``scripts/probe.py``."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
import torch
import yaml

from layercollapse.probing import probe_layer, probe_per_layer, split_indices
from scripts import probe


def _separable(n: int = 300, d: int = 8, num_classes: int = 3, seed: int = 0):
    """Clases gaussianas con medias muy separadas: linealmente separables casi seguro."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    centers = 10.0 * torch.eye(num_classes, d)
    return centers[y] + 0.5 * torch.randn(n, d, generator=g), y


def test_split_is_fixed_and_disjoint():
    a, b = split_indices(50, seed=3), split_indices(50, seed=3)
    assert all(torch.equal(x, y) for x, y in zip((a.train, a.val, a.test), (b.train, b.val, b.test)))
    joined = torch.cat([a.train, a.val, a.test])
    assert sorted(joined.tolist()) == list(range(50))
    assert (len(a.test), len(a.val), len(a.train)) == (10, 10, 30)


def test_separable_data_gives_perfect_accuracy():
    X, y = _separable()
    result = probe_layer(X, y, split_indices(len(y)))
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["val_accuracy"] == pytest.approx(1.0)


def test_random_labels_give_chance_accuracy():
    torch.manual_seed(0)
    n, num_classes = 2000, 2
    X = torch.randn(n, 16)
    y = torch.randint(0, num_classes, (n,))
    result = probe_layer(X, y, split_indices(n))
    # 400 ejemplos de test: desviación típica de la accuracy al azar ~0.025.
    assert abs(result["accuracy"] - 1 / num_classes) < 0.08


def test_probe_per_layer_ranks_informative_layer_higher():
    X, y = _separable(n=200, num_classes=2)
    noise = torch.randn(200, 8, generator=torch.Generator().manual_seed(1))
    reps = torch.stack([noise, X, noise])  # (L+1=3, P, D): solo la capa intermedia informa
    rows = probe_per_layer(reps, y)
    assert [r["layer"] for r in rows] == [0, 1, 2]
    assert [r["depth"] for r in rows] == [0.0, 0.5, 1.0]
    assert rows[1]["accuracy"] == pytest.approx(1.0)
    assert max(rows[0]["accuracy"], rows[2]["accuracy"]) < 0.8


def test_cli_end_to_end(tmp_path, monkeypatch, tiny_gpt_neox, tiny_tokenizer):
    # Dataset sintético en memoria: la clase la decide el carácter repetido.
    texts = [("a" if i % 2 else "z") * (5 + i % 7) for i in range(40)]
    labels = [i % 2 for i in range(40)]
    output = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32"},
        "probe_data": {"dataset": "local", "split": "train", "num_examples": 40,
                       "max_length": 16},
        "probe": {"l2_grid": [0.01, 1.0], "max_iter": 50},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 8},
        "output": {"dir": str(output)},
    }))
    monkeypatch.setattr(sys, "argv", ["probe.py", "--config", str(config)])
    monkeypatch.setattr(probe, "load_labeled_texts", lambda *args: (texts, labels))
    monkeypatch.setattr(probe, "load_model", lambda *args, **kwargs: (tiny_gpt_neox, tiny_tokenizer, "cpu"))
    probe.main()

    df = pd.read_csv(output / "probe_per_layer.csv")
    num_layers = tiny_gpt_neox.config.num_hidden_layers
    assert {"layer", "depth", "accuracy"} <= set(df.columns)
    assert df["layer"].tolist() == list(range(num_layers + 1))
    assert df["depth"].tolist() == [layer / num_layers for layer in range(num_layers + 1)]
    assert df["accuracy"].between(0, 1).all()
    # La media de embeddings ya distingue el carácter: la capa 0 debe acertar todo.
    assert df["accuracy"].iloc[0] == pytest.approx(1.0)


def test_l2_selection_does_not_see_test_set():
    # Si la regularización se eligiera mirando el test, cambiar las etiquetas de test
    # cambiaría la l2 elegida o la accuracy de validación.
    from layercollapse.probing import probe_layer, split_indices

    torch.manual_seed(0)
    X = torch.randn(60, 5, dtype=torch.float64)
    y = (X[:, 0] + 0.5 * torch.randn(60, dtype=torch.float64) > 0).long()
    split = split_indices(60, seed=1)
    a = probe_layer(X, y, split, num_classes=2, l2_grid=(1e-3, 1e-1, 10.0))
    y_flipped = y.clone()
    y_flipped[split.test] = 1 - y_flipped[split.test]
    b = probe_layer(X, y_flipped, split, num_classes=2, l2_grid=(1e-3, 1e-1, 10.0))
    assert (a["l2"], a["val_accuracy"]) == (b["l2"], b["val_accuracy"])
    assert b["accuracy"] == pytest.approx(1 - a["accuracy"])
