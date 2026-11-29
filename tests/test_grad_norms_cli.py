"""Prueba el CSV de gradientes con modelo y datos locales."""

from __future__ import annotations

import sys

import pandas as pd
import torch
import yaml

from layercollapse.gradients import qk_grad_norms
from scripts import grad_norms


def test_cli_saves_mean_batch_norms(tmp_path, monkeypatch, tiny_gpt_neox, tiny_tokenizer):
    prompts = ["Hola", "Capa a capa", "Otra capa"]
    output = tmp_path / "results" / "tiny"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny:gpt_neox", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 3, "max_length": 16},
        "runtime": {"seed": 0, "device": "cpu", "batch_size": 2},
        "output": {"dir": str(output)},
    }))
    monkeypatch.setattr(sys, "argv", ["grad_norms.py", "--config", str(config)])
    monkeypatch.setattr(grad_norms, "load_prompts", lambda *args: prompts)
    monkeypatch.setattr(
        grad_norms, "load_model", lambda *args: (tiny_gpt_neox, tiny_tokenizer, torch.device("cpu")),
    )

    grad_norms.main()

    first, second = [
        qk_grad_norms(tiny_gpt_neox, tiny_tokenizer(texts, padding=True, return_tensors="pt"))
        for texts in (prompts[:2], prompts[2:])
    ]
    expected = pd.DataFrame({
        "layer": [1, 2],
        "depth": [0.5, 1.0],
        **{key: [(first[i][key] + second[i][key]) / 2 for i in (1, 2)] for key in ("q", "k")},
    })
    saved = pd.read_csv(output / "qk_grads_per_layer.csv")
    pd.testing.assert_frame_equal(saved, expected, rtol=1e-6, atol=0)
