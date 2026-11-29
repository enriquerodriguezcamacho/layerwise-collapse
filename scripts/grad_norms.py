"""Guarda las normas de gradiente por capa en ``qk_grads_per_layer.csv``.

Uso:
    python scripts/grad_norms.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from layercollapse.config import load_config
from layercollapse.data import load_prompts
from layercollapse.gradients import qk_grad_norms
from layercollapse.models import load_model


def run_grad_norms(cfg: dict[str, Any]) -> pd.DataFrame:
    """Guarda por capa la media aritmética de las normas calculadas por lote."""
    model_cfg, data, runtime = cfg["model"], cfg["data"], cfg["runtime"]
    torch.manual_seed(runtime["seed"])
    batch_size = runtime.get("batch_size", 1)
    model, tokenizer, device = load_model(
        model_cfg["name"], model_cfg["revision"], model_cfg["dtype"], runtime["device"],
    )
    tokenizer.padding_side = "right"
    prompts = load_prompts(data["dataset"], data.get("subset"), data["split"], data["num_prompts"])

    rows = []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start:start + batch_size], return_tensors="pt", padding=True,
            truncation=True, max_length=data["max_length"], return_attention_mask=True,
        ).to(device)
        if not batch["attention_mask"][:, 1:].any():
            continue
        norms = qk_grad_norms(model, batch)
        rows.extend({"layer": layer, **values} for layer, values in norms.items())

    if not rows:
        raise ValueError("Se necesita al menos un prompt con dos tokens para calcular la loss causal.")
    result = pd.DataFrame(rows).groupby("layer", as_index=False).mean()
    result.insert(1, "depth", result["layer"] / model.config.num_hidden_layers)
    output = Path(cfg["output"]["dir"])
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "qk_grads_per_layer.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    print(run_grad_norms(load_config(args.config)))


if __name__ == "__main__":
    main()
