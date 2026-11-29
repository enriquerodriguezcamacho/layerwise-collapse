"""Prueba del barrido completo con dos modelos diminutos construidos en CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from layercollapse.config import load_config, merge_configs
from scripts import extract_metrics, sweep


def test_sweep_tiny_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_gpt_neox, tiny_mamba,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: ["Hola", "Capa a capa"])

    def reject_download(*args, **kwargs) -> None:
        pytest.fail("El barrido tiny no debe consultar Hugging Face")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", reject_download)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", reject_download)
    Path("default.yaml").write_text(
        "model: {revision: main, dtype: float32}\n"
        "data: {dataset: local, split: test, num_prompts: 2, max_length: 16}\n"
        "metrics: {alpha: 1.0, compute: [prompt_entropy, dataset_entropy]}\n"
        "runtime: {device: cpu, seed: 0, batch_size: 2}\n"
    )
    for architecture in ("gpt_neox", "mamba"):
        Path(f"{architecture}.yaml").write_text(
            "extends: default.yaml\n"
            f'model: {{name: "tiny:{architecture}"}}\n'
            f"output: {{dir: results/{architecture}}}\n"
        )
    monkeypatch.setattr(sys, "argv", ["sweep.py", "gpt_neox.yaml", "mamba.yaml"])

    sweep.main()

    combined = pd.read_csv("results/sweep/metrics_all.csv")
    assert combined["family"].tolist() == ["gpt_neox"] * 3 + ["mamba"] * 3
    csv_paths = []
    for architecture, model in (("gpt_neox", tiny_gpt_neox), ("mamba", tiny_mamba)):
        per_layer = pd.read_csv(f"results/{architecture}/metrics_per_layer.csv")
        rows = combined[combined["family"] == architecture].reset_index(drop=True)
        assert rows["model"].tolist() == [f"tiny:{architecture}"] * 3
        assert rows["params"].tolist() == [sum(p.numel() for p in model.parameters())] * 3
        assert rows["layer"].tolist() == [0, 1, 2]
        assert rows["depth"].tolist() == [0, 0.5, 1]
        pd.testing.assert_frame_equal(rows[per_layer.columns], per_layer)
        path = f"{architecture}.csv"
        rows.to_csv(path, index=False)
        csv_paths.append(path)

    monkeypatch.setattr(sys, "argv", ["sweep.py", "--collect", *csv_paths])
    sweep.main()
    pd.testing.assert_frame_equal(pd.read_csv("results/sweep/metrics_all.csv"), combined)


def test_dgx_llama_config_runs_with_tiny_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs/models/llama-3-8b.yaml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_metrics, "load_prompts", lambda *args: ["Hola", "Capa a capa"])
    cfg = merge_configs(load_config(config_path), {
        "model": {"name": "tiny:llama"},
        "runtime": {"device": "cpu"},
    })

    summary, metadata = extract_metrics.extract_metrics(cfg)

    assert metadata["model"] == "tiny:llama"
    assert metadata["family"] == "llama"
    assert summary["depth"].tolist() == [0, 0.5, 1]
    assert summary[cfg["metrics"]["compute"]].notna().all().all()
    for filename, row_count in (("metrics_per_prompt.csv", 6), ("metrics_per_layer.csv", 3)):
        assert len(pd.read_csv(Path(cfg["output"]["dir"]) / filename)) == row_count
