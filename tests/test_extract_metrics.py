"""Prueba del CLI de extracción con datos y modelo locales."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
import torch
import yaml

from layercollapse.metrics import dataset_effective_rank, dataset_entropy
from layercollapse.models import hidden_states
from scripts import extract_metrics


def test_cli_batches_and_saves_prompt_means(tmp_path, monkeypatch, tiny_gpt_neox, tiny_tokenizer):
    prompts = ["Hola", "Capa a capa", "Otra capa"]
    output = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 3, "max_length": 16},
        "metrics": {"compute": ["prompt_entropy"], "alpha": 1.0},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 2},
        "output": {"dir": str(output), "save_representations": True},
    }))
    monkeypatch.setattr(sys, "argv", ["extract_metrics.py", "--config", str(config)])
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: prompts)
    monkeypatch.setattr(
        extract_metrics, "load_model", lambda *args: (tiny_gpt_neox, tiny_tokenizer, "cpu"),
    )
    batches = []
    original_extract = extract_metrics.batched_hidden_states

    def record_batch(model, tok, texts, device, max_length):
        batches.append(texts)
        return original_extract(model, tok, texts, device, max_length)

    monkeypatch.setattr(extract_metrics, "batched_hidden_states", record_batch)
    extract_metrics.main()

    assert batches == [prompts[:2], prompts[2:]]
    expected = torch.stack([
        torch.stack([Z.mean(dim=0) for Z in hidden_states(tiny_gpt_neox, tiny_tokenizer, text)])
        for text in prompts
    ], dim=1)
    saved = torch.load(output / "prompt_representations.pt", weights_only=True)
    torch.testing.assert_close(saved, expected, atol=1e-5, rtol=0)
    rows = pd.read_csv(output / "metrics_per_prompt.csv")
    assert list(zip(rows["prompt"], rows["layer"])) == [
        (i, layer) for i in range(len(prompts)) for layer in range(expected.shape[0])
    ]
    assert (output / "metrics_per_layer.csv").is_file()


def test_cli_writes_dataset_metrics_and_depth(tmp_path, monkeypatch, tiny_gpt_neox, tiny_tokenizer):
    prompts = ["Hola", "Capa a capa", "Otra capa", "Entropia de dataset"]
    output = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 4, "max_length": 32},
        "metrics": {"compute": ["prompt_entropy", "dataset_entropy", "dataset_effective_rank"],
                    "alpha": 1.0},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 3},
        "output": {"dir": str(output)},
    }))
    monkeypatch.setattr(sys, "argv", ["extract_metrics.py", "--config", str(config)])
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: prompts)
    monkeypatch.setattr(
        extract_metrics, "load_model", lambda *args: (tiny_gpt_neox, tiny_tokenizer, "cpu"),
    )
    extract_metrics.main()

    per_layer = pd.read_csv(output / "metrics_per_layer.csv")
    num_layers = tiny_gpt_neox.config.num_hidden_layers
    assert list(per_layer["layer"]) == list(range(num_layers + 1))
    assert {"depth", "prompt_entropy", "dataset_entropy", "dataset_effective_rank"} <= set(per_layer)
    assert per_layer["depth"].tolist() == [layer / num_layers for layer in range(num_layers + 1)]

    per_prompt = pd.read_csv(output / "metrics_per_prompt.csv")
    assert "depth" in per_prompt and "dataset_entropy" not in per_prompt
    assert (per_prompt["depth"] == per_prompt["layer"] / num_layers).all()

    # Referencia: medias por prompt extraídas sin lotes (sin padding) en cada capa.
    reps = torch.stack([
        torch.stack([Z.mean(dim=0) for Z in hidden_states(tiny_gpt_neox, tiny_tokenizer, text)])
        for text in prompts
    ], dim=1)
    expected_H = [dataset_entropy(R) for R in reps]
    expected_r = [dataset_effective_rank(R) for R in reps]
    assert per_layer["dataset_entropy"].tolist() == pytest.approx(expected_H, abs=1e-4)
    assert per_layer["dataset_effective_rank"].tolist() == pytest.approx(expected_r, abs=1e-4)


def test_cli_rejects_unknown_metric(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 1, "max_length": 8},
        "metrics": {"compute": ["no_existe"], "alpha": 1.0},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 1},
        "output": {"dir": str(tmp_path / "results")},
    }))
    monkeypatch.setattr(sys, "argv", ["extract_metrics.py", "--config", str(config)])
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: ["Hola"])
    monkeypatch.setattr(extract_metrics, "load_model", lambda *args: (None, None, "cpu"))
    with pytest.raises(ValueError, match="no_existe"):
        extract_metrics.main()
