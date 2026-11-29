"""Prueba del CLI de extracción con datos y modelo locales."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
import torch
import yaml

from layercollapse.metrics import (
    center_and_normalize_rows,
    center_views,
    dataset_effective_rank,
    dataset_entropy,
    infonce,
    matrix_entropy,
)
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
        extract_metrics, "load_model", lambda *args, **kwargs: (tiny_gpt_neox, tiny_tokenizer, "cpu"),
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
        extract_metrics, "load_model", lambda *args, **kwargs: (tiny_gpt_neox, tiny_tokenizer, "cpu"),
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
    # Dataset entropy como en la referencia: medias centradas sobre prompts y normalizadas.
    expected_ref = [matrix_entropy(center_and_normalize_rows(R)) for R in reps]
    assert per_layer["dataset_entropy"].tolist() == pytest.approx(expected_ref, abs=1e-4)

    # Prompt entropy: tokens de cada prompt centrados y normalizados antes de la Gram, como
    # ``normalize`` + ``compute_entropy`` de Skean et al. (antes se usaba Z sin preprocesar).
    states = [hidden_states(tiny_gpt_neox, tiny_tokenizer, text) for text in prompts]
    for layer in range(num_layers + 1):
        got = per_prompt[per_prompt["layer"] == layer]["prompt_entropy"].tolist()
        Zs = [s[layer] for s in states]
        ref = [matrix_entropy(center_and_normalize_rows(Z)) for Z in Zs]
        raw = [matrix_entropy(Z) for Z in Zs]
        assert got == pytest.approx(ref, abs=1e-4)
        assert got != pytest.approx(raw, abs=1e-4)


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
    monkeypatch.setattr(extract_metrics, "load_model", lambda *args, **kwargs: (None, None, "cpu"))
    with pytest.raises(ValueError, match="no_existe"):
        extract_metrics.main()


def test_cli_writes_augmentation_metrics(tmp_path, monkeypatch, tiny_gpt_neox, tiny_tokenizer):
    prompts = ["Hola mundo", "Capa a capa", "Otra capa mas", "Colapso representacional"]
    output = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 4, "max_length": 32},
        "metrics": {"compute": ["prompt_entropy", "infonce", "lidar", "dime"], "alpha": 1.0,
                    "num_views": 3, "aug_prob": 0.0, "temperature": 0.5},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 2},
        "output": {"dir": str(output)},
    }))
    monkeypatch.setattr(sys, "argv", ["extract_metrics.py", "--config", str(config)])
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: prompts)
    monkeypatch.setattr(
        extract_metrics, "load_model", lambda *args, **kwargs: (tiny_gpt_neox, tiny_tokenizer, "cpu"),
    )
    extract_metrics.main()

    per_layer = pd.read_csv(output / "metrics_per_layer.csv")
    num_layers = tiny_gpt_neox.config.num_hidden_layers
    assert list(per_layer["layer"]) == list(range(num_layers + 1))
    assert {"infonce", "lidar", "dime"} <= set(per_layer)
    assert per_layer[["infonce", "lidar", "dime"]].notna().all().all()
    assert "infonce" not in pd.read_csv(output / "metrics_per_prompt.csv")

    # Con aug_prob = 0 las vistas son el prompt original sin perturbar, así que InfoNCE debe
    # coincidir con la calculada sobre K copias (centradas y normalizadas) de las medias
    # extraídas sin augmentations.
    reps = torch.stack([
        torch.stack([Z.mean(dim=0) for Z in hidden_states(tiny_gpt_neox, tiny_tokenizer, text)])
        for text in prompts
    ], dim=1)                                                   # (L+1, P, D)
    views = reps[:, :, None, :].expand(-1, -1, 3, -1)
    expected = [infonce(center_views(V), temperature=0.5) for V in views]
    assert per_layer["infonce"].tolist() == pytest.approx(expected, abs=1e-4)
    assert (per_layer["lidar"] >= 1.0 - 1e-9).all()


def test_view_means_shape_and_perturbation(tiny_gpt_neox, tiny_tokenizer):
    cfg = {"data": {"max_length": 16}, "runtime": {"seed": 0},
           "metrics": {"num_views": 2, "aug_prob": 0.5, "aug_method": "replace"}}
    views = extract_metrics.view_means(tiny_gpt_neox, tiny_tokenizer, ["Hola mundo", "Adios"], cfg)
    L, D = tiny_gpt_neox.config.num_hidden_layers, tiny_gpt_neox.config.hidden_size
    assert views.shape == (L + 1, 2, 2, D)
    assert not torch.allclose(views[-1, :, 0], views[-1, :, 1])   # las vistas difieren
    with pytest.raises(ValueError, match="num_views"):
        extract_metrics.view_means(tiny_gpt_neox, tiny_tokenizer, ["Hola"],
                                   {**cfg, "metrics": {"num_views": 1}})


def test_augmentation_metrics_ignore_common_shift_per_view():
    """Sumar un vector común a todos los prompts de una vista no cambia nada tras centrar."""
    torch.manual_seed(0)
    # Vistas = prompt + ruido pequeño, para que haya invarianza que medir.
    views = (torch.randn(2, 6, 1, 8) + 0.1 * torch.randn(2, 6, 3, 8)).double()  # (L+1, P, K, D)
    shift = 50.0 * torch.randn(2, 1, 3, 8).double()               # distinto por capa y vista
    cfg = {"metrics": {"alpha": 1.0, "temperature": 0.1}, "runtime": {"seed": 0}}
    names = ["infonce", "lidar", "dime"]
    base = extract_metrics.augmentation_metrics_per_layer(views, names, cfg)
    shifted = extract_metrics.augmentation_metrics_per_layer(views + shift, names, cfg)
    pd.testing.assert_frame_equal(base, shifted, atol=1e-6, rtol=1e-6)
    # Sin centrar, la componente común domina los cosenos e InfoNCE se acerca a log P.
    raw = [infonce(V + s) for V, s in zip(views, shift)]
    assert min(raw) > base["infonce"].max()
